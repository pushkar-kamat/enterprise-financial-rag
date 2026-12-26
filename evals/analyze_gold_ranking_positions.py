import json
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from financial_rag.embeddings.model import embedding_model
from financial_rag.vectorstore.qdrant import qdrant_client

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "evals/datasets/financial_policy_qa.json"
OUTPUT_PATH = ROOT / "evals/results/gold_ranking_positions_v1.json"

COLLECTION_NAME = "financial_policies_bge_large"
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

TOP_K = 50
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Copy GOLD_EVIDENCE and the existing helper functions
# chunk_key() and normalize() from candidate_depth_comparison.py.

import runpy

from candidate_depth_comparison import GOLD_EVIDENCE, chunk_key

benchmark_module = runpy.run_path(
    str(ROOT / "evals/candidate_depth_comparison.py")
)

GOLD_EVIDENCE = benchmark_module["GOLD_EVIDENCE"]
chunk_key = benchmark_module["chunk_key"]


def main():
    questions = json.loads(DATASET_PATH.read_text())

    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512,
        device=DEVICE,
    )

    report = []

    for index, question in enumerate(questions, start=1):
        qid = question["id"]
        print(f"[{index:02d}/{len(questions)}] {qid}")

        embedding = embedding_model.encode(
            question["question"],
            normalize_embeddings=True,
        ).tolist()

        result = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=embedding,
            limit=TOP_K,
            with_payload=True,
        )

        points = result.points

        pairs = []
        for point in points:
            text = (point.payload or {}).get("text", "").strip()
            if not text:
                raise ValueError(f"Missing text: {qid}, {point.id}")
            pairs.append((question["question"], text))

        scores = reranker.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        ranked = sorted(
            zip(points, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        dense_positions = {
            chunk_key(
                point.payload.get("document"),
                point.payload.get("section"),
                point.payload.get("chunk_id"),
            ): rank
            for rank, point in enumerate(points, start=1)
        }

        reranked_positions = {
            chunk_key(
                point.payload.get("document"),
                point.payload.get("section"),
                point.payload.get("chunk_id"),
            ): (rank, float(score))
            for rank, (point, score) in enumerate(ranked, start=1)
        }

        gold_results = []

        for document, section, chunk_id in GOLD_EVIDENCE[qid]:
            key = chunk_key(document, section, chunk_id)

            dense_rank = dense_positions.get(key)
            reranked = reranked_positions.get(key)

            gold_results.append({
                "document": document,
                "section": section,
                "chunk_id": chunk_id,
                "dense_rank": dense_rank,
                "reranked_rank": reranked[0] if reranked else None,
                "reranker_score": reranked[1] if reranked else None,
                "retrieved": dense_rank is not None,
            })

        report.append({
            "id": qid,
            "question": question["question"],
            "gold_evidence": gold_results,
        })

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()