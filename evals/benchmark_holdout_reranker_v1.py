
import json
import statistics
import time
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]

CANDIDATES_PATH = (
    ROOT / "evals/results/retrieval_holdout_candidates_v1.json"
)
GRADING_PATH = (
    ROOT / "evals/results/retrieval_holdout_grading_report_v1.json"
)
OUTPUT_PATH = (
    ROOT / "evals/results/retrieval_holdout_reranker_benchmark_v1.json"
)

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
TOP_K = 5
CANDIDATE_K = 50
BATCH_SIZE = 16


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def candidate_key(chunk):
    return (
        chunk["document"],
        chunk["section"],
        chunk["chunk_id"],
    )


def calculate_metrics(ranked_chunks, all_chunks, k=5):
    """
    Binary relevance:
        Grades 1 and 2 are relevant.

    Graded relevance:
        Uses original grades 0, 1, 2 for nDCG.
        Gain = 2^grade - 1.
    """

    top = ranked_chunks[:k]

    relevant_total = sum(
        c["relevance_grade"] >= 1 for c in all_chunks
    )

    relevant_retrieved = sum(
        c["relevance_grade"] >= 1 for c in top
    )

    precision = relevant_retrieved / k

    recall = (
        relevant_retrieved / relevant_total
        if relevant_total else 0.0
    )

    reciprocal_rank = 0.0

    for rank, chunk in enumerate(top, start=1):
        if chunk["relevance_grade"] >= 1:
            reciprocal_rank = 1.0 / rank
            break

    def dcg(chunks):
        score = 0.0
        for rank, chunk in enumerate(chunks, start=1):
            grade = chunk["relevance_grade"]
            gain = (2 ** grade) - 1
            score += gain / __import__("math").log2(rank + 1)
        return score

    ideal = sorted(
        all_chunks,
        key=lambda c: c["relevance_grade"],
        reverse=True
    )[:k]

    ideal_dcg = dcg(ideal)
    actual_dcg = dcg(top)

    ndcg = actual_dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"mrr@{k}": reciprocal_rank,
        f"ndcg@{k}": ndcg,
        "relevant_in_top_k": relevant_retrieved,
        "relevant_in_candidate_pool": relevant_total,
    }


def aggregate(results):
    metric_names = [
        f"precision@{TOP_K}",
        f"recall@{TOP_K}",
        f"mrr@{TOP_K}",
        f"ndcg@{TOP_K}",
    ]

    return {
        metric: statistics.mean(
            r["metrics"][metric] for r in results
        )
        for metric in metric_names
    }


def main():
    candidates_data = load_json(CANDIDATES_PATH)
    grading_data = load_json(GRADING_PATH)

    candidate_questions = candidates_data["questions"]
    graded_questions = grading_data["questions"]

    graded_by_id = {
        q["id"]: q for q in graded_questions
    }

    if set(q["id"] for q in candidate_questions) != set(graded_by_id):
        raise ValueError("Candidate and grading question IDs do not match.")

    if len(candidate_questions) != 24:
        raise ValueError(
            f"Expected 24 questions, found {len(candidate_questions)}."
        )

    # Detect available hardware.
    if torch.cuda.is_available():
        device = "cuda"
    elif (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        device = "mps"
    else:
        device = "cpu"

    print("=" * 65)
    print("HOLDOUT CROSSENCODER RERANKING BENCHMARK")
    print("=" * 65)
    print("Model:", MODEL_NAME)
    print("Device:", device)
    print("Questions:", len(candidate_questions))
    print("Candidate depth:", CANDIDATE_K)
    print("Evaluation K:", TOP_K)

    print("\nLoading CrossEncoder...")
    model = CrossEncoder(
        MODEL_NAME,
        max_length=512,
        device=device,
    )

    dense_results = []
    reranked_results = []
    latencies = []

    for question_index, question_data in enumerate(
        candidate_questions, start=1
    ):
        question_id = question_data["id"]
        question = question_data["question"]

        graded_question = graded_by_id[question_id]

        graded_chunks = {
            candidate_key(c): c
            for c in graded_question["chunks"]
        }

        candidates = []

        for candidate in question_data["all_candidates"]:
            key = candidate_key(candidate)

            if key not in graded_chunks:
                raise ValueError(
                    f"Missing grade for {question_id}: {key}"
                )

            graded = graded_chunks[key]

            if graded.get("relevance_grade") not in (0, 1, 2):
                raise ValueError(
                    f"Invalid relevance grade for {question_id}: {key}"
                )

            if candidate["text"] != graded["text"]:
                raise ValueError(
                    f"Text mismatch for {question_id}: {key}"
                )

            candidates.append({
                **candidate,
                "relevance_grade": graded["relevance_grade"],
                "reason": graded.get("reason", ""),
            })

        if len(candidates) != CANDIDATE_K:
            raise ValueError(
                f"{question_id}: expected {CANDIDATE_K} candidates, "
                f"found {len(candidates)}."
            )

        # Original dense ranking.
        dense_ranked = sorted(
            candidates,
            key=lambda c: c["dense_rank"]
        )

        dense_metrics = calculate_metrics(
            dense_ranked, candidates, TOP_K
        )

        dense_results.append({
            "question_id": question_id,
            "metrics": dense_metrics,
        })

        # CrossEncoder reranking of the same candidate pool.
        pairs = [
            (question, candidate["text"])
            for candidate in candidates
        ]

        start = time.perf_counter()

        scores = model.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )

        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        reranked = []

        for candidate, score in zip(candidates, scores):
            reranked.append({
                **candidate,
                "cross_encoder_score": float(score),
            })

        reranked.sort(
            key=lambda c: c["cross_encoder_score"],
            reverse=True
        )

        reranked_metrics = calculate_metrics(
            reranked, candidates, TOP_K
        )

        reranked_results.append({
            "question_id": question_id,
            "metrics": reranked_metrics,
            "reranker_latency_seconds": elapsed,
            "top_5": [
                {
                    "document": c["document"],
                    "section": c["section"],
                    "chunk_id": c["chunk_id"],
                    "dense_rank": c["dense_rank"],
                    "cross_encoder_score": c["cross_encoder_score"],
                    "relevance_grade": c["relevance_grade"],
                }
                for c in reranked[:TOP_K]
            ],
        })

        print(
            f"[{question_index:02d}/24] {question_id} | "
            f"Dense nDCG: {dense_metrics['ndcg@5']:.4f} | "
            f"Reranked nDCG: {reranked_metrics['ndcg@5']:.4f} | "
            f"Latency: {elapsed:.3f}s"
        )

    dense_summary = aggregate(dense_results)
    reranked_summary = aggregate(reranked_results)

    deltas = {
        metric: reranked_summary[metric] - dense_summary[metric]
        for metric in dense_summary
    }

    output = {
        "metadata": {
            "dataset": "retrieval_holdout_reranker_benchmark_v1",
            "question_count": len(candidate_questions),
            "candidate_depth": CANDIDATE_K,
            "evaluation_k": TOP_K,
            "reranker_model": MODEL_NAME,
            "device": device,
            "relevance_source": (
                "Gemini-assisted provisional relevance grades"
            ),
            "relevance_definition": {
                "binary": "Grade >= 1 is relevant",
                "graded": "Original 0/1/2 grades; gain = 2^grade - 1",
            },
            "latency_note": (
                "Measures CrossEncoder scoring time per question; "
                "excludes model loading and initial setup."
            ),
        },
        "dense_baseline": {
            "summary": dense_summary,
            "per_question": dense_results,
        },
        "crossencoder_reranked": {
            "summary": reranked_summary,
            "per_question": reranked_results,
            "latency": {
                "mean_seconds": statistics.mean(latencies),
                "median_seconds": statistics.median(latencies),
                "p95_seconds": sorted(latencies)[
                    min(len(latencies) - 1, int(0.95 * len(latencies)))
                ],
                "total_seconds": sum(latencies),
            },
        },
        "metric_deltas": deltas,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\n" + "=" * 65)
    print("BENCHMARK SUMMARY")
    print("=" * 65)

    print(f"{'Metric':<20} {'Dense':>12} {'Reranked':>12} {'Delta':>12}")

    for metric in dense_summary:
        print(
            f"{metric:<20} "
            f"{dense_summary[metric]:>12.4f} "
            f"{reranked_summary[metric]:>12.4f} "
            f"{deltas[metric]:>+12.4f}"
        )

    print("\nMean reranker latency:", f"{statistics.mean(latencies):.3f}s")
    print("Total reranker time:", f"{sum(latencies):.2f}s")
    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
