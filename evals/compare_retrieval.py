
import json
from pathlib import Path
from statistics import mean

from financial_rag.embeddings.model import embedding_model
from financial_rag.vectorstore.qdrant import qdrant_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "financial_policy_qa.json"
OUTPUT_PATH = PROJECT_ROOT / "evals" / "results" / "retrieval_comparison.json"

COLLECTIONS = {
    "baseline": "financial_policies_bge_large",
    "v2": "financial_policies_bge_large_v2",
}

TOP_K = 5


def normalize(value: str) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def retrieve(collection_name: str, query: str):
    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    result = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=TOP_K,
        with_payload=True,
    )

    return result.points


def evaluate_question(question: dict, collection_name: str) -> dict:
    documents = question["relevant_documents"]
    sections = question["relevant_sections"]

    if len(documents) != len(sections):
        raise ValueError(
            f"{question['id']}: relevant_documents and "
            "relevant_sections have different lengths."
        )

    gold_pairs = {
        (normalize(document), normalize(section))
        for document, section in zip(documents, sections)
    }

    points = retrieve(collection_name, question["question"])

    retrieved = []
    matched_pairs = set()
    relevant_ranks = []

    for rank, point in enumerate(points, start=1):
        payload = point.payload or {}

        document = normalize(payload.get("document", ""))
        section = normalize(payload.get("section", ""))

        pair = (document, section)
        is_relevant = pair in gold_pairs

        if is_relevant:
            matched_pairs.add(pair)
            relevant_ranks.append(rank)

        retrieved.append({
            "rank": rank,
            "document": payload.get("document"),
            "section": payload.get("section"),
            "chunk_id": payload.get("chunk_id"),
            "score": float(point.score) if point.score is not None else None,
            "relevant": is_relevant,
        })

    relevant_chunks = sum(item["relevant"] for item in retrieved)

    precision_at_5 = relevant_chunks / TOP_K
    recall_at_5 = len(matched_pairs) / len(gold_pairs) if gold_pairs else 0.0
    hit_rate_at_5 = 1.0 if relevant_chunks else 0.0
    mrr_at_5 = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0

    return {
        "id": question["id"],
        "question": question["question"],
        "precision_at_5": precision_at_5,
        "recall_at_5": recall_at_5,
        "hit_rate_at_5": hit_rate_at_5,
        "mrr_at_5": mrr_at_5,
        "relevant_pairs_found": len(matched_pairs),
        "relevant_pairs_total": len(gold_pairs),
        "retrieved": retrieved,
    }


def summarize(results: list[dict]) -> dict:
    return {
        "question_count": len(results),
        "hit_rate_at_5": mean(r["hit_rate_at_5"] for r in results),
        "precision_at_5": mean(r["precision_at_5"] for r in results),
        "recall_at_5": mean(r["recall_at_5"] for r in results),
        "mrr_at_5": mean(r["mrr_at_5"] for r in results),
    }


def main():
    with DATASET_PATH.open() as file:
        questions = json.load(file)

    report = {
        "methodology": {
            "top_k": TOP_K,
            "embedding_model": "BAAI/bge-large-en-v1.5",
            "relevance_rule": "Exact normalized document + section match",
            "recall_definition": (
                "Fraction of gold document-section pairs retrieved "
                "at least once within top 5."
            ),
            "precision_definition": (
                "Relevant retrieved chunks divided by 5."
            ),
            "mrr_definition": (
                "Reciprocal rank of the first relevant retrieved chunk."
            ),
            "llm_calls": 0,
        },
        "collections": {},
    }

    for label, collection_name in COLLECTIONS.items():
        print(f"\nEvaluating {label}: {collection_name}")

        results = []

        for index, question in enumerate(questions, start=1):
            result = evaluate_question(question, collection_name)
            results.append(result)

            print(
                f"[{index:02d}/{len(questions)}] {question['id']} "
                f"| Hit={result['hit_rate_at_5']:.0f} "
                f"| P@5={result['precision_at_5']:.3f} "
                f"| R@5={result['recall_at_5']:.3f} "
                f"| MRR@5={result['mrr_at_5']:.3f}"
            )

        report["collections"][label] = {
            "collection_name": collection_name,
            "summary": summarize(results),
            "questions": results,
        }

    baseline = report["collections"]["baseline"]["summary"]
    v2 = report["collections"]["v2"]["summary"]

    report["comparison"] = {
        metric: {
            "baseline": baseline[metric],
            "v2": v2[metric],
            "delta": v2[metric] - baseline[metric],
        }
        for metric in (
            "hit_rate_at_5",
            "precision_at_5",
            "recall_at_5",
            "mrr_at_5",
        )
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n========== RETRIEVAL COMPARISON ==========")
    print(f"{'Metric':<20} {'Baseline':>12} {'V2':>12} {'Delta':>12}")

    for metric, values in report["comparison"].items():
        print(
            f"{metric:<20} "
            f"{values['baseline']:>12.4f} "
            f"{values['v2']:>12.4f} "
            f"{values['delta']:>+12.4f}"
        )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
