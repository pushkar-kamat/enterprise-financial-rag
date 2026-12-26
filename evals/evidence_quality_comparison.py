
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

GRADED_DATASET = (
    ROOT / "evals/datasets/evidence_relevance_v2.json"
)
RERANK_REPORT = (
    ROOT / "evals/results/rerank_comparison.json"
)
OUTPUT = (
    ROOT / "evals/results/evidence_quality_comparison.json"
)

K = 5
RELEVANT_THRESHOLD = 1
DIRECT_THRESHOLD = 2


def chunk_key(chunk):
    return (chunk["document"], str(chunk["chunk_id"]))


def dcg_at_k(grades, k):
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades[:k], start=1)
    )


def ndcg_at_k(retrieved_grades, judged_grades, k):
    actual_dcg = dcg_at_k(retrieved_grades, k)

    ideal_grades = sorted(judged_grades, reverse=True)
    ideal_dcg = dcg_at_k(ideal_grades, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def evaluate(retrieved, judged_chunks):
    grades_by_key = {
        chunk_key(chunk): chunk["relevance_grade"]
        for chunk in judged_chunks
    }

    retrieved_grades = []
    unjudged = []

    for chunk in retrieved[:K]:
        key = chunk_key(chunk)

        if key not in grades_by_key:
            unjudged.append({
                "document": chunk["document"],
                "chunk_id": chunk["chunk_id"],
            })
            retrieved_grades.append(0)
        else:
            retrieved_grades.append(grades_by_key[key])

    # Fail rather than silently treating missing judgments as irrelevant.
    if unjudged:
        raise ValueError(
            f"Found {len(unjudged)} unjudged retrieved chunks: {unjudged}"
        )

    # Pad to K so precision always uses K as its denominator.
    padded_grades = retrieved_grades + [0] * (K - len(retrieved_grades))

    precision = sum(
        grade >= RELEVANT_THRESHOLD for grade in padded_grades
    ) / K

    first_direct_rank = next(
        (
            rank
            for rank, grade in enumerate(retrieved_grades, start=1)
            if grade >= DIRECT_THRESHOLD
        ),
        None,
    )

    mrr = (
        1.0 / first_direct_rank
        if first_direct_rank is not None
        else 0.0
    )

    judged_grades = [
        chunk["relevance_grade"] for chunk in judged_chunks
    ]

    return {
        "ndcg_at_5": round(
            ndcg_at_k(retrieved_grades, judged_grades, K), 4
        ),
        "precision_at_5": round(precision, 4),
        "mrr_direct_at_5": round(mrr, 4),
        "retrieved_grades": retrieved_grades,
        "first_direct_rank": first_direct_rank,
    }


def main():
    graded_data = json.loads(GRADED_DATASET.read_text())
    rerank_data = json.loads(RERANK_REPORT.read_text())

    graded_by_id = {
        question["id"]: question
        for question in graded_data
    }

    report_by_id = {
        question["id"]: question
        for question in rerank_data["questions"]
    }

    if len(graded_by_id) != len(graded_data):
        raise ValueError("Duplicate question IDs in graded dataset")

    if len(report_by_id) != len(rerank_data["questions"]):
        raise ValueError("Duplicate question IDs in reranking report")

    if set(graded_by_id) != set(report_by_id):
        raise ValueError(
            "Question ID mismatch between graded dataset and reranking report"
        )

    for question in graded_data:
        for chunk in question["chunks"]:
            if chunk.get("relevance_grade") not in (0, 1, 2):
                raise ValueError(
                    f"Invalid or missing grade: {question['id']} "
                    f"{chunk['document']} chunk {chunk['chunk_id']}"
                )

    results = []

    for question_id, judged_question in graded_by_id.items():
        if question_id not in report_by_id:
            raise ValueError(
                f"{question_id} missing from reranking report"
            )

        report_question = report_by_id[question_id]

        if judged_question["question"] != report_question["question"]:
            raise ValueError(
                f"Question text mismatch for {question_id}"
            )

        judged_chunks = judged_question["chunks"]

        dense = evaluate(
            report_question["dense_top5"],
            judged_chunks,
        )

        reranked = evaluate(
            report_question["reranked_top5"],
            judged_chunks,
        )

        results.append({
            "id": question_id,
            "question": judged_question["question"],
            "dense": dense,
            "reranked": reranked,
            "delta": {
                metric: round(
                    reranked[metric] - dense[metric], 4
                )
                for metric in (
                    "ndcg_at_5",
                    "precision_at_5",
                    "mrr_direct_at_5",
                )
            },
        })

    metric_names = (
        "ndcg_at_5",
        "precision_at_5",
        "mrr_direct_at_5",
    )

    dense_summary = {
        metric: round(
            mean(item["dense"][metric] for item in results), 4
        )
        for metric in metric_names
    }

    reranked_summary = {
        metric: round(
            mean(item["reranked"][metric] for item in results), 4
        )
        for metric in metric_names
    }

    delta_summary = {
        metric: round(
            reranked_summary[metric] - dense_summary[metric], 4
        )
        for metric in metric_names
    }

    output = {
        "configuration": {
            "k": K,
            "question_count": len(results),
            "judged_question_count": len(graded_data),
            "relevance_threshold": RELEVANT_THRESHOLD,
            "direct_evidence_threshold": DIRECT_THRESHOLD,
            "ndcg_gain": "2^relevance_grade - 1",
            "ndcg_ideal_pool": (
                "All judged chunks for each question"
            ),
        },
        "summary": {
            "dense_retrieval": dense_summary,
            "reranked_retrieval": reranked_summary,
            "delta": delta_summary,
        },
        "questions": results,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2))

    print("\nEvidence Quality Comparison")
    print("=" * 65)
    print(f"Questions evaluated: {len(results)}")

    for metric in metric_names:
        print(f"\n{metric}")
        print(f"  Dense:    {dense_summary[metric]:.4f}")
        print(f"  Reranked: {reranked_summary[metric]:.4f}")
        print(f"  Delta:    {delta_summary[metric]:+.4f}")

    print("\nPer-question results")
    print("-" * 65)

    for item in results:
        print(f"\n{item['id']}")
        for metric in metric_names:
            dense_value = item["dense"][metric]
            rerank_value = item["reranked"][metric]
            delta = item["delta"][metric]

            print(
                f"  {metric}: "
                f"{dense_value:.4f} -> {rerank_value:.4f} "
                f"({delta:+.4f})"
            )

    print(f"\nReport saved: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
