import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "evals/datasets/financial_policy_qa.json"
DENSE_PATH = ROOT / "evals/results/paired_rag_v1/dense_answers.json"
RERANKED_PATH = ROOT / "evals/results/paired_rag_v1/reranked_answers.json"

OUTPUT_DIR = ROOT / "evals/results/paired_rag_v1"
CHECKPOINT_PATH = OUTPUT_DIR / "paired_evaluation_checkpoint_v1.json"
REPORT_PATH = OUTPUT_DIR / "paired_evaluation_report_v1.json"

JUDGE_MODEL = "gemini-3.5-flash-lite"

QUESTION_IDS = None

MAX_RETRIES = 5
RETRY_DELAY = 5


def atomic_save(path: Path, data: dict):
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp_path.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text())


def load_checkpoint():
    if CHECKPOINT_PATH.exists():
        return load_json(CHECKPOINT_PATH)

    return {
        "judge_model": JUDGE_MODEL,
        "results": {},
    }


def load_and_validate_inputs():
    dataset = load_json(DATASET_PATH)
    dense = load_json(DENSE_PATH)
    reranked = load_json(RERANKED_PATH)

    expected_ids = {item["id"] for item in dataset}

    dense_ids = [item["question_id"] for item in dense]
    reranked_ids = [item["question_id"] for item in reranked]

    if len(dense_ids) != len(set(dense_ids)):
        raise ValueError("Duplicate question IDs in dense answers.")

    if len(reranked_ids) != len(set(reranked_ids)):
        raise ValueError("Duplicate question IDs in reranked answers.")

    if set(dense_ids) != expected_ids:
        raise ValueError("Dense answer IDs do not match the QA dataset.")

    if set(reranked_ids) != expected_ids:
        raise ValueError("Reranked answer IDs do not match the QA dataset.")

    dense_map = {item["question_id"]: item for item in dense}
    reranked_map = {item["question_id"]: item for item in reranked}
    expected_map = {item["id"]: item for item in dataset}

    for question_id in expected_ids:
        d = dense_map[question_id]
        r = reranked_map[question_id]

        if d["question"] != r["question"]:
            raise ValueError(f"Question mismatch: {question_id}")

        if d["question"] != expected_map[question_id]["question"]:
            raise ValueError(f"Dataset question mismatch: {question_id}")

        if d["status"] != "success" or r["status"] != "success":
            raise ValueError(f"Unsuccessful answer record: {question_id}")

        if d["strategy"] != "dense" or r["strategy"] != "reranked":
            raise ValueError(f"Unexpected strategy: {question_id}")

    return expected_map, dense_map, reranked_map


def build_citation_context(record):
    """
    Add the retrieved-source index mapping to the context.

    This lets the citation judge resolve references such as
    'Source 3' against the actual retrieved source metadata.
    """
    context = list(record["retrieval_context"])

    source_lines = ["Retrieved source metadata and index mapping:"]

    for index, source in enumerate(record.get("sources", []), start=1):
        source_lines.append(
            f"Source {index}: "
            f"Document={source.get('document')}; "
            f"Section={source.get('section')}; "
            f"Chunk ID={source.get('chunk_id')}"
        )

    context.append("\n".join(source_lines))
    return context


def build_metrics(judge):
    correctness = GEval(
        name="Policy Correctness",
        criteria=(
            "Evaluate whether the actual answer is factually correct, "
            "complete, and consistent with the expected answer for the "
            "specific question.\n\n"
            "Apply these rules strictly:\n"
            "1. Identify every material requirement in the expected answer.\n"
            "2. Verify that the actual answer addresses every material "
            "requirement, not merely the main topic.\n"
            "3. Treat numerical thresholds, exception bands, approval "
            "authorities, separate concurrences, dates, conditions, and "
            "required outcomes as material policy facts.\n"
            "4. A missing material requirement is a correctness defect, "
            "even when the rest of the answer is accurate.\n"
            "5. A contradictory statement is a correctness defect even "
            "if another part of the answer contains the correct information.\n"
            "6. Do not infer an approval requirement that is not stated "
            "in the expected answer.\n"
            "7. Do not penalize additional details that are accurate, "
            "relevant, and consistent with the expected answer.\n"
            "8. Treat slash-separated authority designations such as "
            "'CA4 / Senior Credit Manager' as one policy-stated designation "
            "unless the expected answer explicitly requires separate approvals.\n\n"
            "Scoring guidance:\n"
            "- 1.0: All material requirements are correctly addressed; "
            "no material contradictions.\n"
            "- 0.8: Correct overall, with only a minor non-material omission.\n"
            "- 0.6: At least one material requirement is missing or incomplete.\n"
            "- 0.4: Multiple material requirements are missing, or a major "
            "policy condition is misunderstood.\n"
            "- 0.2: A critical policy fact is incorrect, such as a threshold, "
            "exception category, or approval authority.\n"
            "- 0.0: The answer fails to answer the question or is fundamentally "
            "incorrect.\n\n"
            "Do not award a passing score merely because the answer contains "
            "some correct information. Completeness and consistency are "
            "required for a high score."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=0.8,
    )

    citation_support = GEval(
        name="Citation Accuracy",
        criteria=(
            "Evaluate citations by comparing the actual answer with the "
            "retrieval context and source metadata. The answer may cite sources "
            "using a full document filename, abbreviated policy identifier, "
            "section title, chunk ID, or a source index that maps to the "
            "provided source metadata. These are all acceptable citation forms "
            "when they identify the correct retrieved source. "
            "Do not claim that citations are missing when the answer explicitly "
            "provides document names, sections and chunk IDs. "
            "Verify whether each cited source actually supports the associated "
            "claim. Penalize fabricated references, incorrect mappings, "
            "unsupported claims and genuinely missing citations. "
            "Do not penalize formatting differences or require a particular "
            "citation syntax."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge,
        threshold=0.7,
    )

    return {
        "faithfulness": FaithfulnessMetric(
            threshold=0.7,
            model=judge,
            include_reason=True,
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=0.7,
            model=judge,
            include_reason=True,
        ),
        "correctness": correctness,
        "citation_support": citation_support,
    }


def evaluate_one(metric, test_case):
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            metric.measure(test_case)

            return {
                "score": metric.score,
                "reason": getattr(metric, "reason", None),
                "success": getattr(metric, "success", None),
                "status": "success",
                "attempts": attempt,
            }

        except Exception as exc:
            last_error = str(exc)

            print(f"    Attempt {attempt}/{MAX_RETRIES} failed: {last_error[:250]}")

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)

    return {
        "score": None,
        "reason": None,
        "success": None,
        "status": "error",
        "error": last_error,
        "attempts": MAX_RETRIES,
    }


def evaluate_record(record, expected, metrics, checkpoint, key):
    question_id = record["question_id"]
    strategy = record["strategy"]

    if question_id not in checkpoint["results"]:
        checkpoint["results"][question_id] = {}

    result = checkpoint["results"][question_id]

    if strategy not in result:
        result[strategy] = {
            "latency_seconds": record.get("latency_seconds"),
            "metrics": {},
        }

    metric_results = result[strategy]["metrics"]

    original_context = record["retrieval_context"]

    base_case = LLMTestCase(
        input=record["question"],
        actual_output=record["actual_answer"],
        expected_output=expected["expected_answer"],
        retrieval_context=original_context,
    )

    for metric_name, metric in metrics.items():
        # Citation-support GEval is excluded because its
        # previous judgments were demonstrably unreliable.
        if metric_name == "citation_support":
            continue

        # Reuse successful evaluations.
        existing_result = metric_results.get(metric_name)

        if existing_result and existing_result.get("status") == "success":
            continue

        print(f"  {question_id} | {strategy} | {metric_name}")

        metric_result = evaluate_one(metric, base_case)

        metric_results[metric_name] = metric_result

        atomic_save(CHECKPOINT_PATH, checkpoint)

        if metric_result["status"] == "success":
            print(f"    Score: {metric_result['score']}")
        else:
            print("    Evaluation failed; checkpoint preserved.")

    # Run deterministic citation validation only if it is missing.
    if "citation_reference_validation" not in result[strategy]:
        print(f"  {question_id} | {strategy} | citation_reference_validation")

        validation = validate_citation_references(record)

        result[strategy]["citation_reference_validation"] = validation

        atomic_save(CHECKPOINT_PATH, checkpoint)

        print(f"    Citation status: {validation['status']}")


def generate_report(checkpoint):
    scores = defaultdict(lambda: defaultdict(list))
    paired = defaultdict(dict)
    errors = []

    score_metrics = (
        "faithfulness",
        "answer_relevancy",
        "correctness",
    )

    citation_validation = {
        strategy: {
            "valid": 0,
            "invalid": 0,
            "no_citations": 0,
            "missing": 0,
            "total": 0,
            "errors": [],
        }
        for strategy in ("dense", "reranked")
    }

    for question_id, strategies in checkpoint["results"].items():
        for strategy in ("dense", "reranked"):
            if strategy not in strategies:
                citation_validation[strategy]["missing"] += 1
                citation_validation[strategy]["total"] += 1
                continue

            result = strategies[strategy]

            # Collect primary LLM evaluation metrics.
            for metric_name in score_metrics:
                metric_result = result.get("metrics", {}).get(metric_name)

                if metric_result is None:
                    errors.append(
                        {
                            "question_id": question_id,
                            "strategy": strategy,
                            "metric": metric_name,
                            "error": "Evaluation missing.",
                        }
                    )
                    continue

                if metric_result.get("status") != "success":
                    errors.append(
                        {
                            "question_id": question_id,
                            "strategy": strategy,
                            "metric": metric_name,
                            "error": metric_result.get("error"),
                        }
                    )
                    continue

                score = metric_result.get("score")

                if score is None:
                    continue

                scores[strategy][metric_name].append(score)

                paired[metric_name].setdefault(question_id, {})[strategy] = score

            # Collect deterministic citation-reference validation.
            validation = result.get("citation_reference_validation")

            citation_validation[strategy]["total"] += 1

            if validation is None:
                citation_validation[strategy]["missing"] += 1
                continue

            status = validation.get("status", "missing")

            if status not in ("valid", "invalid", "no_citations"):
                status = "missing"

            citation_validation[strategy][status] += 1

            if validation.get("errors"):
                citation_validation[strategy]["errors"].append(
                    {
                        "question_id": question_id,
                        "errors": validation["errors"],
                    }
                )

    # Primary metric summary.
    summary = {}

    for strategy in ("dense", "reranked"):
        summary[strategy] = {}

        for metric_name in score_metrics:
            values = scores[strategy][metric_name]

            summary[strategy][metric_name] = {
                "mean_score": round(mean(values), 4) if values else None,
                "evaluated": len(values),
            }

    # Paired comparison of primary metrics only.
    paired_summary = {}

    for metric_name in score_metrics:
        questions = paired[metric_name]
        deltas = []

        for question_id, values in questions.items():
            if "dense" in values and "reranked" in values:
                deltas.append(values["reranked"] - values["dense"])

        paired_summary[metric_name] = {
            "paired_questions": len(deltas),
            "mean_delta_reranked_minus_dense": (
                round(mean(deltas), 4) if deltas else None
            ),
            "reranked_better": sum(delta > 0 for delta in deltas),
            "dense_better": sum(delta < 0 for delta in deltas),
            "tied": sum(delta == 0 for delta in deltas),
        }

    report = {
        "judge_model": JUDGE_MODEL,
        "summary": summary,
        "paired_comparison": paired_summary,
        "citation_reference_validation": citation_validation,
        "errors": errors,
        "completed_questions": len(checkpoint["results"]),
    }

    atomic_save(REPORT_PATH, report)

    return report


def validate_citation_references(record):
    answer = record["actual_answer"]
    sources = record.get("sources", [])

    errors = []
    matched_sources = set()
    citation_count = 0

    available_chunks = {
        str(source.get("chunk_id"))
        for source in sources
        if source.get("chunk_id") is not None
    }

    # Validate references such as Source 1, Source 2, etc.
    source_indices = re.findall(
        r"\bsource\s*#?\s*(\d+)\b",
        answer,
        flags=re.IGNORECASE,
    )

    for index_text in source_indices:
        citation_count += 1
        index = int(index_text)

        if 1 <= index <= len(sources):
            matched_sources.add(index - 1)
        else:
            errors.append(
                f"Source index {index} does not exist "
                f"(available sources: {len(sources)})."
            )

    # Validate policy identifiers such as CRP-001 and CEP-006.
    policy_ids = set(
        re.findall(
            r"\b(?:CRP|CEP|CDAS|LOP)-\d{3}\b",
            answer,
            flags=re.IGNORECASE,
        )
    )

    for policy_id in policy_ids:
        citation_count += 1

        matching_indices = [
            i
            for i, source in enumerate(sources)
            if policy_id.upper() in str(source.get("document", "")).upper()
        ]

        if matching_indices:
            matched_sources.update(matching_indices)
        else:
            errors.append(
                f"Policy identifier {policy_id} "
                "was not found in retrieved source metadata."
            )

    # Validate explicit chunk references, including plural references.
    chunk_matches = re.findall(
        r"\bchunks?\s*#?\s*((?:\d+\s*(?:,\s*)?)*)",
        answer,
        flags=re.IGNORECASE,
    )

    for match in chunk_matches:
        chunk_ids = re.findall(r"\d+", match)

        for chunk_id in chunk_ids:
            citation_count += 1

            if chunk_id in available_chunks:
                for i, source in enumerate(sources):
                    if str(source.get("chunk_id")) == chunk_id:
                        matched_sources.add(i)
            else:
                errors.append(
                    f"Chunk ID {chunk_id} was not found in retrieved source metadata."
                )

    # Determine final validation status.
    if citation_count == 0:
        status = "no_citations"
    elif errors:
        status = "invalid"
    else:
        status = "valid"

    return {
        "status": status,
        "citation_count": citation_count,
        "matched_source_indices": sorted(index + 1 for index in matched_sources),
        "errors": errors,
    }


def main():
    load_dotenv(ROOT / ".env")

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("Missing GOOGLE_API_KEY or GEMINI_API_KEY.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    expected_map, dense_map, reranked_map = load_and_validate_inputs()
    checkpoint = load_checkpoint()

    judge = GeminiModel(
        model=JUDGE_MODEL,
        api_key=api_key,
    )

    metrics = build_metrics(judge)

    question_ids = QUESTION_IDS if QUESTION_IDS is not None else set(expected_map)

    print(f"Questions selected: {len(question_ids)}")
    print(f"Judge model: {JUDGE_MODEL}")

    for question_id in sorted(question_ids):
        if question_id not in expected_map:
            raise ValueError(f"Unknown question ID: {question_id}")

        print(f"\nEvaluating {question_id}")

        evaluate_record(
            dense_map[question_id],
            expected_map[question_id],
            metrics,
            checkpoint,
            question_id,
        )

        evaluate_record(
            reranked_map[question_id],
            expected_map[question_id],
            metrics,
            checkpoint,
            question_id,
        )

    report = generate_report(checkpoint)

    print("\nEvaluation summary")
    print(json.dumps(report["summary"], indent=2))
    print("\nPaired comparison")
    print(json.dumps(report["paired_comparison"], indent=2))
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
