
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = ROOT / "evals"

BENCHMARK_PATH = (
    EVALS_DIR / "datasets" / "retrieval_benchmark_v1.json"
)

OUTPUT_PATH = (
    EVALS_DIR / "results" / "retrieval_benchmark_evaluation_v1.json"
)

K_VALUES = [1, 3, 5, 10, 20]


def dcg(relevances, k):
    """Discounted cumulative gain with exponential relevance."""
    return sum(
        (2 ** relevance - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(relevances[:k], start=1)
    )


def ndcg(relevances, k):
    actual_dcg = dcg(relevances, k)
    ideal_relevances = sorted(relevances, reverse=True)
    ideal_dcg = dcg(ideal_relevances, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def precision_at_k(relevances, k, threshold):
    relevant_count = sum(
        relevance >= threshold
        for relevance in relevances[:k]
    )
    return relevant_count / k


def recall_at_k(relevances, k, threshold):
    total_relevant = sum(
        relevance >= threshold
        for relevance in relevances
    )

    if total_relevant == 0:
        return 0.0

    retrieved_relevant = sum(
        relevance >= threshold
        for relevance in relevances[:k]
    )

    return retrieved_relevant / total_relevant


def reciprocal_rank_at_k(relevances, k, threshold):
    for rank, relevance in enumerate(relevances[:k], start=1):
        if relevance >= threshold:
            return 1.0 / rank

    return 0.0


def evaluate_ranking(candidates, rank_field):
    ranked = sorted(
        candidates,
        key=lambda candidate: candidate[rank_field],
    )

    relevances = [
        candidate["relevance_grade"]
        for candidate in ranked
    ]

    results = {}

    for k in K_VALUES:
        results[f"precision_any_at_{k}"] = precision_at_k(
            relevances, k, threshold=1
        )

        results[f"precision_direct_at_{k}"] = precision_at_k(
            relevances, k, threshold=2
        )

        results[f"recall_any_at_{k}"] = recall_at_k(
            relevances, k, threshold=1
        )

        results[f"recall_direct_at_{k}"] = recall_at_k(
            relevances, k, threshold=2
        )

        results[f"mrr_any_at_{k}"] = reciprocal_rank_at_k(
            relevances, k, threshold=1
        )

        results[f"mrr_direct_at_{k}"] = reciprocal_rank_at_k(
            relevances, k, threshold=2
        )

        results[f"ndcg_at_{k}"] = ndcg(relevances, k)

    return results


def validate_benchmark(questions):
    if len(questions) != 20:
        raise ValueError(
            f"Expected 20 questions, found {len(questions)}"
        )

    seen_question_ids = set()

    for question in questions:
        qid = question["id"]

        if qid in seen_question_ids:
            raise ValueError(f"Duplicate question ID: {qid}")

        seen_question_ids.add(qid)

        candidates = question["candidates"]

        if len(candidates) != 20:
            raise ValueError(
                f"{qid}: expected 20 candidates, found {len(candidates)}"
            )

        for rank_field in ("dense_rank", "reranked_rank"):
            ranks = sorted(
                candidate[rank_field]
                for candidate in candidates
            )

            if ranks != list(range(1, 21)):
                raise ValueError(
                    f"{qid}: invalid {rank_field} coverage"
                )

        for candidate in candidates:
            grade = candidate["relevance_grade"]

            if grade not in (0, 1, 2):
                raise ValueError(
                    f"{qid}: invalid relevance grade {grade}"
                )


def aggregate_results(per_question):
    metric_names = list(
        next(iter(per_question.values())).keys()
    )

    return {
        metric: mean(
            result[metric]
            for result in per_question.values()
        )
        for metric in metric_names
    }


def compare_methods(dense, reranked):
    comparison = {}

    for metric in dense:
        dense_value = dense[metric]
        reranked_value = reranked[metric]

        comparison[metric] = {
            "dense": dense_value,
            "reranked": reranked_value,
            "delta": reranked_value - dense_value,
        }

    return comparison


def main():
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(BENCHMARK_PATH)

    benchmark = json.loads(
        BENCHMARK_PATH.read_text(encoding="utf-8")
    )

    questions = benchmark["questions"]
    validate_benchmark(questions)

    per_question = {
        "dense": {},
        "reranked": {},
    }

    grade_counts = Counter()

    for question in questions:
        qid = question["id"]
        candidates = question["candidates"]

        for candidate in candidates:
            grade_counts[candidate["relevance_grade"]] += 1

        per_question["dense"][qid] = evaluate_ranking(
            candidates,
            rank_field="dense_rank",
        )

        per_question["reranked"][qid] = evaluate_ranking(
            candidates,
            rank_field="reranked_rank",
        )

    dense_summary = aggregate_results(
        per_question["dense"]
    )

    reranked_summary = aggregate_results(
        per_question["reranked"]
    )

    comparison = compare_methods(
        dense_summary,
        reranked_summary,
    )

    # Calculate per-question wins, ties, and losses.
    outcomes = {}

    for metric in dense_summary:
        wins = 0
        ties = 0
        losses = 0

        for qid in per_question["dense"]:
            dense_value = per_question["dense"][qid][metric]
            reranked_value = per_question["reranked"][qid][metric]

            if reranked_value > dense_value:
                wins += 1
            elif reranked_value < dense_value:
                losses += 1
            else:
                ties += 1

        outcomes[metric] = {
            "reranked_wins": wins,
            "ties": ties,
            "reranked_losses": losses,
        }

    report = {
        "metadata": {
            "benchmark_id": benchmark["metadata"]["benchmark_id"],
            "benchmark_version": benchmark["metadata"]["version"],
            "questions_evaluated": len(questions),
            "candidates_evaluated": sum(
                len(question["candidates"])
                for question in questions
            ),
            "k_values": K_VALUES,
            "relevance_thresholds": {
                "any_relevance": "grade >= 1",
                "direct_evidence": "grade == 2",
            },
            "ndcg_gain": "2^relevance_grade - 1",
            "aggregation": "Macro average across questions",
            "recall_scope": "Judged top-20 candidate pool only",
        },
        "grade_distribution": {
            str(grade): grade_counts[grade]
            for grade in (0, 1, 2)
        },
        "summary": {
            "dense": dense_summary,
            "reranked": reranked_summary,
        },
        "comparison": comparison,
        "per_question_outcomes": outcomes,
        "per_question": per_question,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== BENCHMARK EVALUATION ==========")
    print("Questions:", len(questions))
    print("Candidates:", sum(
        len(question["candidates"])
        for question in questions
    ))
    print("Grade distribution:", dict(grade_counts))

    print("\n========== DENSE VS RERANKED ==========")

    for k in K_VALUES:
        print(f"\n--- K = {k} ---")

        for metric in (
            f"precision_any_at_{k}",
            f"precision_direct_at_{k}",
            f"recall_any_at_{k}",
            f"recall_direct_at_{k}",
            f"mrr_any_at_{k}",
            f"mrr_direct_at_{k}",
            f"ndcg_at_{k}",
        ):
            result = comparison[metric]

            print(
                f"{metric:24} "
                f"Dense={result['dense']:.4f} | "
                f"Reranked={result['reranked']:.4f} | "
                f"Delta={result['delta']:+.4f}"
            )

    print("\n========== OUTPUT ==========")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
