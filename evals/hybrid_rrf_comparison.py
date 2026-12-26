
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

RERANK_REPORT_PATH = ROOT / "evals/results/rerank_comparison.json"
GRADED_DATASET_PATH = ROOT / "evals/datasets/evidence_relevance_v2.json"
OUTPUT_PATH = ROOT / "evals/results/hybrid_rrf_comparison.json"

FINAL_K = 5
RRF_K = 60


def chunk_key(item):
    return (
        str(item.get("document", "")),
        str(item.get("chunk_id", "")),
    )


def load_json(path):
    with path.open() as file:
        return json.load(file)


def build_judgments(graded_questions):
    judgments = {}

    for question in graded_questions:
        qid = question["id"]
        judgments[qid] = {}

        for chunk in question["chunks"]:
            key = chunk_key(chunk)

            if key in judgments[qid]:
                raise ValueError(
                    f"Duplicate judgment: {qid}, {key}"
                )

            grade = chunk.get("relevance_grade")

            if grade not in (0, 1, 2):
                raise ValueError(
                    f"Invalid or missing grade: {qid}, {key}"
                )

            judgments[qid][key] = grade

    return judgments


def validate_candidates(question, judgments):
    candidates = question.get("all_candidates", [])

    if len(candidates) != 20:
        raise ValueError(
            f"{question['id']}: expected 20 candidates, "
            f"found {len(candidates)}"
        )

    dense_ranks = set()
    reranked_ranks = set()
    candidate_keys = set()

    for candidate in candidates:
        key = chunk_key(candidate)

        if key not in judgments:
            raise ValueError(
                f"Unjudged candidate: {question['id']}, {key}"
            )

        if key in candidate_keys:
            raise ValueError(
                f"Duplicate candidate: {question['id']}, {key}"
            )

        candidate_keys.add(key)

        dense_rank = candidate["dense_rank"]
        reranked_rank = candidate["reranked_rank"]

        dense_ranks.add(dense_rank)
        reranked_ranks.add(reranked_rank)

    expected_ranks = set(range(1, 21))

    if dense_ranks != expected_ranks:
        raise ValueError(
            f"{question['id']}: invalid dense ranks"
        )

    if reranked_ranks != expected_ranks:
        raise ValueError(
            f"{question['id']}: invalid reranker ranks"
        )

    return candidates


def reciprocal_rank_fusion(candidates):
    fused = []

    for candidate in candidates:
        dense_rank = candidate["dense_rank"]
        reranked_rank = candidate["reranked_rank"]

        rrf_score = (
            1.0 / (RRF_K + dense_rank)
            + 1.0 / (RRF_K + reranked_rank)
        )

        fused.append({
            **candidate,
            "rrf_score": rrf_score,
        })

    return sorted(
        fused,
        key=lambda item: (
            -item["rrf_score"],
            item["dense_rank"],
        ),
    )


def dcg_at_5(ranked_items, judgments):
    score = 0.0

    for rank, item in enumerate(ranked_items[:FINAL_K], start=1):
        grade = judgments[chunk_key(item)]
        gain = (2 ** grade) - 1
        score += gain / __import__("math").log2(rank + 1)

    return score


def ndcg_at_5(ranked_items, judgments):
    actual_dcg = dcg_at_5(ranked_items, judgments)

    ideal_grades = sorted(
        judgments.values(),
        reverse=True,
    )[:FINAL_K]

    ideal_dcg = sum(
        ((2 ** grade) - 1) / __import__("math").log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )

    return actual_dcg / ideal_dcg if ideal_dcg else 0.0


def precision_at_5(ranked_items, judgments):
    selected = ranked_items[:FINAL_K]

    relevant_count = sum(
        judgments[chunk_key(item)] >= 1
        for item in selected
    )

    return relevant_count / FINAL_K


def mrr_direct_at_5(ranked_items, judgments):
    for rank, item in enumerate(ranked_items[:FINAL_K], start=1):
        if judgments[chunk_key(item)] == 2:
            return 1.0 / rank

    return 0.0


def evaluate_ranking(ranked_items, judgments):
    return {
        "ndcg_at_5": ndcg_at_5(ranked_items, judgments),
        "precision_at_5": precision_at_5(ranked_items, judgments),
        "mrr_direct_at_5": mrr_direct_at_5(
            ranked_items,
            judgments,
        ),
    }


def summarize(results):
    return {
        metric: mean(result[metric] for result in results)
        for metric in (
            "ndcg_at_5",
            "precision_at_5",
            "mrr_direct_at_5",
        )
    }


def main():
    rerank_report = load_json(RERANK_REPORT_PATH)
    graded_questions = load_json(GRADED_DATASET_PATH)

    report_questions = rerank_report["questions"]

    judgments_by_question = build_judgments(graded_questions)

    report_ids = [q["id"] for q in report_questions]
    graded_ids = [q["id"] for q in graded_questions]

    if len(report_ids) != len(set(report_ids)):
        raise ValueError("Duplicate question IDs in reranking report.")

    if len(graded_ids) != len(set(graded_ids)):
        raise ValueError("Duplicate question IDs in graded dataset.")

    if set(report_ids) != set(graded_ids):
        raise ValueError(
            "Question IDs differ between reranking report "
            "and graded dataset."
        )

    dense_results = []
    reranked_results = []
    hybrid_results = []

    report = {
        "configuration": {
            "candidate_k": 20,
            "final_k": FINAL_K,
            "rrf_constant": RRF_K,
            "methods": [
                "dense",
                "cross_encoder",
                "hybrid_rrf",
            ],
            "judgment_rule": (
                "Grade 0 = irrelevant; "
                "Grade 1 = partial/supporting; "
                "Grade 2 = direct evidence"
            ),
        },
        "questions": [],
    }

    for question in report_questions:
        qid = question["id"]
        judgments = judgments_by_question[qid]

        candidates = validate_candidates(question, judgments)

        dense_ranked = sorted(
            candidates,
            key=lambda item: item["dense_rank"],
        )

        reranked = sorted(
            candidates,
            key=lambda item: item["reranked_rank"],
        )

        hybrid_ranked = reciprocal_rank_fusion(candidates)

        dense_metrics = evaluate_ranking(
            dense_ranked,
            judgments,
        )

        reranked_metrics = evaluate_ranking(
            reranked,
            judgments,
        )

        hybrid_metrics = evaluate_ranking(
            hybrid_ranked,
            judgments,
        )

        dense_results.append(dense_metrics)
        reranked_results.append(reranked_metrics)
        hybrid_results.append(hybrid_metrics)

        report["questions"].append({
            "id": qid,
            "question": question["question"],
            "dense_metrics": dense_metrics,
            "reranked_metrics": reranked_metrics,
            "hybrid_metrics": hybrid_metrics,
            "hybrid_top5": [
                {
                    "document": item["document"],
                    "section": item.get("section"),
                    "chunk_id": item["chunk_id"],
                    "dense_rank": item["dense_rank"],
                    "reranked_rank": item["reranked_rank"],
                    "rrf_score": item["rrf_score"],
                    "relevance_grade": judgments[chunk_key(item)],
                }
                for item in hybrid_ranked[:FINAL_K]
            ],
        })

    dense_summary = summarize(dense_results)
    reranked_summary = summarize(reranked_results)
    hybrid_summary = summarize(hybrid_results)

    report["summary"] = {
        "dense": dense_summary,
        "cross_encoder": reranked_summary,
        "hybrid_rrf": hybrid_summary,
        "hybrid_vs_dense": {
            metric: hybrid_summary[metric] - dense_summary[metric]
            for metric in dense_summary
        },
        "hybrid_vs_cross_encoder": {
            metric: hybrid_summary[metric] - reranked_summary[metric]
            for metric in dense_summary
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    print("\n========== HYBRID RRF COMPARISON ==========")
    print(
        f"{'Metric':<22}"
        f"{'Dense':>12}"
        f"{'Cross-Encoder':>16}"
        f"{'Hybrid RRF':>14}"
    )

    for metric in dense_summary:
        print(
            f"{metric:<22}"
            f"{dense_summary[metric]:>12.4f}"
            f"{reranked_summary[metric]:>16.4f}"
            f"{hybrid_summary[metric]:>14.4f}"
        )

    print("\nHybrid RRF vs Dense:")
    for metric, delta in report["summary"]["hybrid_vs_dense"].items():
        print(f"  {metric}: {delta:+.4f}")

    print("\nHybrid RRF vs Cross-Encoder:")
    for metric, delta in report["summary"]["hybrid_vs_cross_encoder"].items():
        print(f"  {metric}: {delta:+.4f}")

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
