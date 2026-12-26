import runpy
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from financial_rag.embeddings.model import embedding_model
from financial_rag.vectorstore.qdrant import qdrant_client

ROOT = Path(__file__).resolve().parents[1]

module = runpy.run_path(
    str(ROOT / "evals/candidate_depth_comparison.py")
)

GOLD_EVIDENCE = module["GOLD_EVIDENCE"]
chunk_key = module["chunk_key"]

COLLECTION = "financial_policies_bge_large"
MODEL = "BAAI/bge-reranker-v2-m3"
TARGETS = {"FP-006", "FP-010", "FP-015", "FP-019"}

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    import json

    questions = json.loads(
        (ROOT / "evals/datasets/financial_policy_qa.json").read_text()
    )

    reranker = CrossEncoder(
        MODEL,
        max_length=512,
        device=DEVICE,
    )

    for question in questions:
        qid = question["id"]

        if qid not in TARGETS:
            continue

        query = question["question"]

        embedding = embedding_model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()

        result = qdrant_client.query_points(
            collection_name=COLLECTION,
            query=embedding,
            limit=50,
            with_payload=True,
        )

        points = result.points

        pairs = [
            (query, (p.payload or {}).get("text", ""))
            for p in points
        ]

        scores = reranker.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        dense = {
            chunk_key(
                p.payload.get("document"),
                p.payload.get("section"),
                p.payload.get("chunk_id"),
            ): rank
            for rank, p in enumerate(points, 1)
        }

        ranked = sorted(
            zip(points, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )

        print("\n" + "=" * 90)
        print(qid, "|", query)

        gold_keys = {
            chunk_key(doc, section, cid)
            for doc, section, cid in GOLD_EVIDENCE[qid]
        }

        gold_ranks = []

        for rank, (point, score) in enumerate(ranked, 1):
            key = chunk_key(
                point.payload.get("document"),
                point.payload.get("section"),
                point.payload.get("chunk_id"),
            )

            if key in gold_keys:
                gold_ranks.append(rank)

        selected_ranks = set(range(1, 6))

        for rank in gold_ranks:
            selected_ranks.update(
                range(max(1, rank - 2), min(50, rank + 2) + 1)
            )

        for rank in sorted(selected_ranks):
            point, score = ranked[rank - 1]
            payload = point.payload or {}

            key = chunk_key(
                payload.get("document"),
                payload.get("section"),
                payload.get("chunk_id"),
            )

            marker = " GOLD" if key in gold_keys else ""

            print(
                f"\nRerank #{rank} | "
                f"Dense #{dense.get(key)} | "
                f"Score {float(score):.4f}{marker}"
            )
            print("Section:", payload.get("section"))
            print("Chunk:", payload.get("chunk_id"))
            print("Text:", payload.get("text", "")[:700])


if __name__ == "__main__":
    main()