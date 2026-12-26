import json
import os
import random
import re
import time
from pathlib import Path

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY is missing from the project's .env file."
    )

JUDGE_MODEL = "gemini-3.5-flash-lite"

DATASET_PATH = ROOT / "evals/datasets/financial_policy_qa.json"
BASELINE_PATH = ROOT / "evals/results/baseline_results.json"

# Separate Gemini files. Do not overwrite the Groq evaluation.
CHECKPOINT_PATH = (
    ROOT / "evals/results/gemini_evaluation_checkpoint.json"
)
REPORT_PATH = (
    ROOT / "evals/results/gemini_evaluation_report.json"
)

# First run: evaluate FP-001 only.
# After confirming it works, change this to None for all questions.
QUESTION_IDS = {"FP-001"}

MAX_ATTEMPTS = 5
BASE_BACKOFF_SECONDS = 5
MAX_BACKOFF_SECONDS = 120

# A short pause between metrics/questions.
METRIC_COOLDOWN_SECONDS = 5
QUESTION_COOLDOWN_SECONDS = 5

METRIC_CONFIG = {
    "FaithfulnessMetric": FaithfulnessMetric,
    "AnswerRelevancyMetric": AnswerRelevancyMetric,
    "ContextualRelevancyMetric": ContextualRelevancyMetric,
}


# --------------------------------------------------
# GEMINI JUDGE
# --------------------------------------------------

def create_judge():
    return GeminiModel(
        model=JUDGE_MODEL,
        api_key=GOOGLE_API_KEY,
    )


def create_metric(metric_name):
    metric_class = METRIC_CONFIG[metric_name]

    return metric_class(
        threshold=0.7,
        include_reason=True,
        model=create_judge(),
    )


# --------------------------------------------------
# JSON UTILITIES
# --------------------------------------------------

def load_json(path, default):
    if not path.exists():
        return default

    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    """Save JSON atomically to protect evaluation checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary_path.replace(path)


# --------------------------------------------------
# ERROR HANDLING AND RETRIES
# --------------------------------------------------

def get_error_text(error):
    return str(error).lower()


def is_rate_limit_error(error):
    message = get_error_text(error)

    indicators = (
        "429",
        "resource_exhausted",
        "resource exhausted",
        "rate_limit",
        "rate limit",
        "quota exceeded",
        "too many requests",
    )

    return any(item in message for item in indicators)


def is_transient_error(error):
    message = get_error_text(error)

    indicators = (
        "429",
        "resource_exhausted",
        "resource exhausted",
        "rate_limit",
        "rate limit",
        "quota exceeded",
        "too many requests",
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "timed out",
        "connection error",
        "temporarily unavailable",
        "internal server error",
    )

    return any(item in message for item in indicators)


def get_retry_delay(error, attempt):
    message = str(error)
    provider_delay = 0.0

    patterns = [
        r"retry in\s+(\d+(?:\.\d+)?)\s*s",
        r"try again in\s+(\d+(?:\.\d+)?)\s*s",
        r"retry[-_ ]after[:= ]+(\d+(?:\.\d+)?)",
    ]

    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)

        if match:
            provider_delay = max(
                provider_delay,
                float(match.group(1)),
            )

    if is_rate_limit_error(error):
        return max(30, provider_delay + 2) + random.uniform(0, 2)

    backoff = min(
        BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)),
        MAX_BACKOFF_SECONDS,
    )

    return max(backoff, provider_delay + 1) + random.uniform(0, 2)


# --------------------------------------------------
# METRIC EVALUATION
# --------------------------------------------------

def evaluate_metric(metric_name, test_case):
    """Run one DeepEval metric with bounded retries."""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        metric = create_metric(metric_name)

        try:
            print(
                f"\nRunning {metric_name} "
                f"(attempt {attempt}/{MAX_ATTEMPTS})..."
            )

            metric.measure(test_case)

            result = {
                "status": "success",
                "score": float(metric.score),
                "threshold": float(metric.threshold),
                "passed": bool(metric.is_successful()),
                "reason": metric.reason,
                "attempts": attempt,
            }

            print(f"Score: {result['score']:.4f}")
            print(f"Threshold: {result['threshold']}")
            print(f"Passed: {result['passed']}")
            print(f"Reason: {result['reason']}")

            return result

        except Exception as error:
            print(f"Evaluation error: {error}")

            if not is_transient_error(error):
                print("Non-transient error. Skipping this metric.")

                return {
                    "status": "error",
                    "error": str(error),
                    "attempts": attempt,
                }

            if attempt == MAX_ATTEMPTS:
                print("Maximum retry attempts reached.")

                return {
                    "status": "error",
                    "error": str(error),
                    "attempts": attempt,
                }

            delay = get_retry_delay(error, attempt)

            print(
                f"Temporary API failure. "
                f"Retrying in {delay:.1f} seconds..."
            )

            time.sleep(delay)

    return {
        "status": "error",
        "error": "Unexpected retry loop exit",
        "attempts": MAX_ATTEMPTS,
    }


# --------------------------------------------------
# TEST CASE
# --------------------------------------------------

def build_test_case(case, baseline_result):
    return LLMTestCase(
        input=case["question"],
        actual_output=baseline_result["actual_answer"],
        expected_output=case["expected_answer"],
        retrieval_context=baseline_result["retrieval_context"],
    )


# --------------------------------------------------
# REPORT GENERATION
# --------------------------------------------------

def generate_report(checkpoint, dataset):
    metric_names = list(METRIC_CONFIG.keys())

    report = {
        "judge_model": JUDGE_MODEL,
        "total_questions": len(dataset),
        "metrics": {},
        "questions": {},
    }

    for metric_name in metric_names:
        successful_scores = []
        passed = 0
        failed = 0
        errors = 0

        for case in dataset:
            metric_result = (
                checkpoint
                .get(case["id"], {})
                .get("metrics", {})
                .get(metric_name, {})
            )

            if metric_result.get("status") == "success":
                successful_scores.append(metric_result["score"])

                if metric_result["passed"]:
                    passed += 1
                else:
                    failed += 1

            elif metric_result.get("status") == "error":
                errors += 1

        report["metrics"][metric_name] = {
            "completed": len(successful_scores),
            "errors": errors,
            "average_score": (
                round(
                    sum(successful_scores) / len(successful_scores),
                    4,
                )
                if successful_scores
                else None
            ),
            "passed": passed,
            "failed": failed,
            "pass_rate": (
                round(passed / len(successful_scores), 4)
                if successful_scores
                else None
            ),
        }

    completed_questions = 0

    for case in dataset:
        case_id = case["id"]
        metrics = checkpoint.get(case_id, {}).get("metrics", {})

        completed = all(
            metrics.get(name, {}).get("status") == "success"
            for name in metric_names
        )

        report["questions"][case_id] = {
            "completed": completed,
            "metrics_completed": sum(
                metrics.get(name, {}).get("status") == "success"
                for name in metric_names
            ),
            "metrics_total": len(metric_names),
        }

        if completed:
            completed_questions += 1

    report["completed_questions"] = completed_questions
    report["incomplete_questions"] = (
        len(dataset) - completed_questions
    )

    return report


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    dataset = load_json(DATASET_PATH, [])
    baseline_results = load_json(BASELINE_PATH, [])
    checkpoint = load_json(CHECKPOINT_PATH, {})

    if not dataset:
        raise RuntimeError("Evaluation dataset is empty.")

    if not baseline_results:
        raise RuntimeError("Baseline results are empty.")

    # Restrict the first run to FP-001.
    if QUESTION_IDS is not None:
        dataset = [
            case for case in dataset
            if case["id"] in QUESTION_IDS
        ]

    if not dataset:
        raise RuntimeError(
            "No matching questions found in the evaluation dataset."
        )

    successful_baselines = {
        result["id"]: result
        for result in baseline_results
        if result.get("status") == "success"
    }

    metric_names = list(METRIC_CONFIG.keys())

    print("=" * 60)
    print("NORTHSTAR FINANCIAL - BASELINE EVALUATION")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Questions in this run: {len(dataset)}")
    print(f"Metrics per question: {len(metric_names)}")
    print(f"Maximum attempts: {MAX_ATTEMPTS}")
    print(f"Checkpoint: {CHECKPOINT_PATH.name}")
    print("=" * 60)

    for index, case in enumerate(dataset, start=1):
        case_id = case["id"]
        baseline_result = successful_baselines.get(case_id)

        if baseline_result is None:
            print(
                f"\n{case_id}: No successful baseline answer. "
                "Skipping."
            )
            continue

        question_checkpoint = checkpoint.setdefault(
            case_id,
            {
                "question": case["question"],
                "metrics": {},
            },
        )

        print(f"\n[{index}/{len(dataset)}] Evaluating {case_id}")
        print(case["question"])

        test_case = build_test_case(case, baseline_result)

        for metric_index, metric_name in enumerate(metric_names):
            existing = question_checkpoint["metrics"].get(metric_name)

            if existing and existing.get("status") == "success":
                print(
                    f"{metric_name}: already completed "
                    f"(score: {existing['score']:.4f})"
                )
                continue

            result = evaluate_metric(metric_name, test_case)

            question_checkpoint["metrics"][metric_name] = result

            # Save immediately after every metric.
            save_json(CHECKPOINT_PATH, checkpoint)

            if metric_index < len(metric_names) - 1:
                time.sleep(METRIC_COOLDOWN_SECONDS)

        completed = all(
            question_checkpoint["metrics"].get(name, {}).get("status")
            == "success"
            for name in metric_names
        )

        print(
            f"\n{case_id}: "
            f"{'COMPLETED' if completed else 'INCOMPLETE'}"
        )

        if index < len(dataset):
            time.sleep(QUESTION_COOLDOWN_SECONDS)

    report = generate_report(checkpoint, dataset)

    save_json(CHECKPOINT_PATH, checkpoint)
    save_json(REPORT_PATH, report)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(
        f"Completed questions: "
        f"{report['completed_questions']}/"
        f"{report['total_questions']}"
    )

    for metric_name, stats in report["metrics"].items():
        print(f"\n{metric_name}")
        print(f"Average score: {stats['average_score']}")
        print(f"Passed: {stats['passed']}")
        print(f"Failed: {stats['failed']}")
        print(f"Errors: {stats['errors']}")

    print("\nCheckpoint:", CHECKPOINT_PATH)
    print("Report:", REPORT_PATH)
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nEvaluation interrupted.")
        print("Completed metrics are safely checkpointed.")
        print("Run the script again to resume.")