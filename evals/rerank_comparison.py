
import json
from pathlib import Path
from statistics import mean

import torch
from sentence_transformers import CrossEncoder

from financial_rag.embeddings.model import embedding_model
from financial_rag.vectorstore.qdrant import qdrant_client

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "evals/datasets/financial_policy_qa.json"
OUTPUT_PATH = ROOT / "evals/results/rerank_comparison.json"

COLLECTION_NAME = "financial_policies_bge_large"

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

CANDIDATE_K = 20
FINAL_K = 5

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def normalize(value):
    return " ".join(str(value or "").strip().casefold().split())


def retrieve_candidates(question):
    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=CANDIDATE_K,
        with_payload=True,
    )

    return result.points


def build_gold_pairs(question):
    documents = question["relevant_documents"]
    sections = question["relevant_sections"]

    if len(documents) != len(sections):
        raise ValueError(
            f"{question['id']}: document and section labels do not align."
        )

    return {
        (normalize(doc), normalize(section))
        for doc, section in zip(documents, sections)
    }


def is_relevant(point, gold_pairs):
    payload = point.payload or {}

    pair = (
        normalize(payload.get("document")),
        normalize(payload.get("section")),
    )

    return pair in gold_pairs


def calculate_metrics(results):
    return {
        "question_count": len(results),
        "hit_rate_at_5": mean(r["hit_rate_at_5"] for r in results),
        "precision_at_5": mean(r["precision_at_5"] for r in results),
        "recall_at_5": mean(r["recall_at_5"] for r in results),
        "mrr_at_5": mean(r["mrr_at_5"] for r in results),
    }


def evaluate_ranking(ranked_points, gold_pairs):
    selected = ranked_points[:FINAL_K]

    relevant_ranks = [
        rank
        for rank, point in enumerate(selected, start=1)
        if is_relevant(point, gold_pairs)
    ]

    relevant_count = len(relevant_ranks)

    return {
        "hit_rate_at_5": float(relevant_count > 0),
        "precision_at_5": relevant_count / FINAL_K,
        "recall_at_5": (
            len({
                (
                    normalize(point.payload.get("document")),
                    normalize(point.payload.get("section")),
                )
                for point in selected
                if is_relevant(point, gold_pairs)
            }) / len(gold_pairs)
            if gold_pairs else 0.0
        ),
        "mrr_at_5": (
            1.0 / relevant_ranks[0] if relevant_ranks else 0.0
        ),
    }


def main():
    with DATASET_PATH.open() as file:
        questions = json.load(file)

    print(f"Loading reranker: {RERANKER_NAME}")
    print(f"Device: {DEVICE}")

    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512,
        device=DEVICE,
    )

    baseline_results = []
    reranked_results = []

    report = {
        "configuration": {
            "collection": COLLECTION_NAME,
            "embedding_model": "BAAI/bge-large-en-v1.5",
            "reranker": RERANKER_NAME,
            "candidate_k": CANDIDATE_K,
            "final_k": FINAL_K,
            "device": DEVICE,
            "relevance_rule": "Exact normalized document + section match",
        },
        "questions": [],
    }

    for index, question in enumerate(questions, start=1):
        print(
            f"\n[{index:02d}/{len(questions)}] "
            f"{question['id']}"
        )

        candidates = retrieve_candidates(question["question"])

        if not candidates:
            raise RuntimeError(
                f"No candidates retrieved for {question['id']}."
            )

        gold_pairs = build_gold_pairs(question)

        # Original dense retrieval ranking.
        dense_top5 = candidates[:FINAL_K]

        # Rerank all retrieved candidates.
        pairs = [
            (
                question["question"],
                point.payload.get("text", ""),
            )
            for point in candidates
        ]

        scores = reranker.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        reranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        reranked_points = [point for point, score in reranked]

        dense_metrics = evaluate_ranking(dense_top5, gold_pairs)
        reranked_metrics = evaluate_ranking(
            reranked_points,
            gold_pairs,
        )

        baseline_results.append(dense_metrics)
        reranked_results.append(reranked_metrics)

        print(
            f"Dense MRR@5={dense_metrics['mrr_at_5']:.3f} "
            f"| Reranked MRR@5={reranked_metrics['mrr_at_5']:.3f}"
        )

        report["questions"].append({
            "id": question["id"],
            "question": question["question"],
            "dense_metrics": dense_metrics,
            "reranked_metrics": reranked_metrics,

            "dense_top5": [
                {
                    "document": p.payload.get("document"),
                    "section": p.payload.get("section"),
                    "chunk_id": p.payload.get("chunk_id"),
                    "score": float(p.score) if p.score is not None else None,
                }
                for p in dense_top5
            ],

            "reranked_top5": [
                {
                    "document": point.payload.get("document"),
                    "section": point.payload.get("section"),
                    "chunk_id": point.payload.get("chunk_id"),
                    "dense_score": (
                        float(point.score)
                        if point.score is not None else None
                    ),
                    "reranker_score": float(score),
                }
                for point, score in reranked[:FINAL_K]
            ],

            "all_candidates": [
                {
                    "dense_rank": dense_rank,
                    "reranked_rank": reranked_rank,
                    "document": point.payload.get("document"),
                    "section": point.payload.get("section"),
                    "chunk_id": point.payload.get("chunk_id"),
                    "dense_score": (
                        float(point.score)
                        if point.score is not None else None
                    ),
                    "reranker_score": float(reranker_score),
                    "text": point.payload.get("text", ""),
                }
                for dense_rank, point in enumerate(candidates, start=1)
                for reranked_rank, (reranked_point, reranker_score)
                in enumerate(reranked, start=1)
                if (
                    point.id == reranked_point.id
                )
            ],
        })

    dense_summary = calculate_metrics(baseline_results)
    reranked_summary = calculate_metrics(reranked_results)

    report["summary"] = {
        "dense_retrieval": dense_summary,
        "reranked_retrieval": reranked_summary,
        "delta": {
            metric: reranked_summary[metric] - dense_summary[metric]
            for metric in (
                "hit_rate_at_5",
                "precision_at_5",
                "recall_at_5",
                "mrr_at_5",
            )
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n========== RERANKING COMPARISON ==========")
    print(
        f"{'Metric':<20} {'Dense':>12} "
        f"{'Reranked':>12} {'Delta':>12}"
    )

    for metric, delta in report["summary"]["delta"].items():
        print(
            f"{metric:<20} "
            f"{dense_summary[metric]:>12.4f} "
            f"{reranked_summary[metric]:>12.4f} "
            f"{delta:>+12.4f}"
        )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
