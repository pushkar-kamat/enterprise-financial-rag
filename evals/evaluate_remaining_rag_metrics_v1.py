import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from evals.evaluate_paired_answers_v1 import (
    build_metrics,
    evaluate_one,
    atomic_save,
)

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "evals/datasets/financial_policy_qa.json"

RESULTS = ROOT / "evals/results"

OUTPUT = RESULTS / "remaining_rag_metrics_v1"
CHECKPOINT = OUTPUT / "checkpoint.json"
REPORT = OUTPUT / "evaluation_report.json"

JUDGE_MODEL = "gemini-3.5-flash-lite"

STRATEGIES = ("dense", "reranked")

GENERATION_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "correctness",
)

RETRIEVAL_NAMES = (
    "contextual_precision",
    "contextual_recall",
    "contextual_relevancy",
)


def load_json(path):
    return json.loads(path.read_text())


def load_inputs():

    dataset = load_json(DATASET)

    expected = {
        item["id"]: item
        for item in dataset
    }

    assert len(expected) == len(dataset)

    versions = {}

    for version in ("paired_rag_v1", "paired_rag_v2"):

        versions[version] = {}

        for strategy in STRATEGIES:

            path = RESULTS / version / f"{strategy}_answers.json"

            records = load_json(path)

            mapping = {
                r["question_id"]: r
                for r in records
            }

            assert len(mapping) == len(records)
            assert set(mapping) == set(expected)

            for qid, record in mapping.items():

                assert record["question"] == expected[qid]["question"]
                assert record["strategy"] == strategy
                assert record["status"] == "success"

                assert isinstance(record["actual_answer"], str)
                assert record["actual_answer"].strip()

                assert record["retrieval_context"]

            versions[version][strategy] = mapping

    # Verify V1 and V2 used identical ordered evidence.

    for strategy in STRATEGIES:

        for qid in expected:

            v1 = versions["paired_rag_v1"][strategy][qid]
            v2 = versions["paired_rag_v2"][strategy][qid]

            if v1["retrieval_context"] != v2["retrieval_context"]:

                raise ValueError(
                    f"Retrieval context mismatch: {strategy}/{qid}"
                )

    print("PASS: Dataset and answer records validated.")
    print("PASS: V1 and V2 ordered retrieval contexts are identical.")

    return expected, versions


def fingerprint_inputs():

    paths = [DATASET, Path(__file__)]

    paths.append(
        ROOT / "evals/evaluate_paired_answers_v1.py"
    )

    for version in ("paired_rag_v1", "paired_rag_v2"):

        for strategy in STRATEGIES:

            paths.append(
                RESULTS / version / f"{strategy}_answers.json"
            )

    digest = hashlib.sha256()

    for path in paths:
        digest.update(path.read_bytes())

    return digest.hexdigest()


def load_checkpoint():

    fingerprint = fingerprint_inputs()

    if CHECKPOINT.exists():

        data = load_json(CHECKPOINT)

        if data["judge_model"] != JUDGE_MODEL:
            raise ValueError("Checkpoint judge model mismatch.")

        if data["input_fingerprint"] != fingerprint:
            raise ValueError(
                "Evaluation inputs or scripts changed. "
                "Archive the existing checkpoint before starting "
                "a different experiment."
            )

        return data

    return {
        "judge_model": JUDGE_MODEL,
        "input_fingerprint": fingerprint,
        "generation": {},
        "retrieval": {},
    }


def get_generation_metrics(judge):

    # Reuse the exact V1 generation metric configuration.

    original_metrics = build_metrics(judge)

    return {
        name: original_metrics[name]
        for name in GENERATION_NAMES
    }


def get_retrieval_metrics(judge):

    return {
        "contextual_precision": ContextualPrecisionMetric(
            model=judge,
            threshold=0.7,
            include_reason=True,
        ),

        "contextual_recall": ContextualRecallMetric(
            model=judge,
            threshold=0.7,
            include_reason=True,
        ),

        "contextual_relevancy": ContextualRelevancyMetric(
            model=judge,
            threshold=0.7,
            include_reason=True,
        ),
    }


def evaluate_record(
    phase,
    record,
    expected,
    metrics,
    checkpoint,
):

    qid = record["question_id"]
    strategy = record["strategy"]

    results = (
        checkpoint[phase]
        .setdefault(qid, {})
        .setdefault(strategy, {})
    )

    test_case = LLMTestCase(
        input=record["question"],
        actual_output=record["actual_answer"],
        expected_output=expected["expected_answer"],
        retrieval_context=record["retrieval_context"],
    )

    for name, metric in metrics.items():

        previous = results.get(name)

        if (
            previous
            and previous["status"] == "success"
            and isinstance(previous.get("score"), (int, float))
        ):
            print(f"  SKIP {qid} | {strategy} | {name}")
            continue

        print(f"  RUN  {qid} | {strategy} | {name}")

        outcome = evaluate_one(metric, test_case)

        if outcome["status"] == "success":

            score = outcome.get("score")

            if not isinstance(score, (int, float)) or not 0 <= score <= 1:
                outcome["status"] = "error"
                outcome["error"] = f"Invalid score: {score}"

        results[name] = outcome

        atomic_save(CHECKPOINT, checkpoint)

        if outcome["status"] != "success":

            raise RuntimeError(
                "Evaluation failed. Checkpoint preserved. "
                f"Details: {outcome.get('error')}"
            )

        print(f"       Score: {outcome['score']}")


def generate_report(checkpoint, question_ids):

    report = {
        "judge_model": JUDGE_MODEL,
        "expected_questions": len(question_ids),
        "generation": {},
        "retrieval": {},
    }

    for phase, names in (
        ("generation", GENERATION_NAMES),
        ("retrieval", RETRIEVAL_NAMES),
    ):

        for strategy in STRATEGIES:

            report[phase][strategy] = {}

            for name in names:

                scores = []

                for qid in question_ids:

                    result = (
                        checkpoint[phase]
                        .get(qid, {})
                        .get(strategy, {})
                        .get(name, {})
                    )

                    if result.get("status") == "success":
                        scores.append(result["score"])

                report[phase][strategy][name] = {
                    "mean_score": (
                        round(mean(scores), 6)
                        if scores else None
                    ),
                    "evaluated": len(scores),
                    "expected": len(question_ids),
                    "complete": len(scores) == len(question_ids),
                }

    atomic_save(REPORT, report)

    print("\nEVALUATION SUMMARY")
    print(json.dumps(report, indent=2))

    print(f"\nCheckpoint: {CHECKPOINT}")
    print(f"Report: {REPORT}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=["generation", "retrieval", "all"],
        default="all",
    )

    parser.add_argument(
        "--questions",
        nargs="+",
        default=None,
    )

    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    api_key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )

    if not api_key:
        raise RuntimeError("Missing Gemini API key.")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    expected, versions = load_inputs()

    checkpoint = load_checkpoint()

    question_ids = sorted(
        args.questions if args.questions else expected
    )

    assert len(question_ids) == len(set(question_ids))

    for qid in question_ids:
        if qid not in expected:
            raise ValueError(f"Unknown question: {qid}")

    judge = GeminiModel(
        model=JUDGE_MODEL,
        api_key=api_key,
    )

    phases = (
        ["generation", "retrieval"]
        if args.phase == "all"
        else [args.phase]
    )

    print(f"\nJudge: {JUDGE_MODEL}")
    print(f"Phase: {args.phase}")
    print(f"Questions selected: {len(question_ids)}")

    try:

        for phase in phases:

            metrics = (
                get_generation_metrics(judge)
                if phase == "generation"
                else get_retrieval_metrics(judge)
            )

            print(f"\nPHASE: {phase.upper()}")

            for qid in question_ids:

                for strategy in STRATEGIES:

                    record = versions["paired_rag_v2"][strategy][qid]

                    evaluate_record(
                        phase,
                        record,
                        expected[qid],
                        metrics,
                        checkpoint,
                    )

    finally:

        generate_report(
            checkpoint,
            sorted(expected),
        )


if __name__ == "__main__":
    main()
