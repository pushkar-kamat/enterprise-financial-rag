
import json
import re
from pathlib import Path
from statistics import mean

from financial_rag.embeddings.model import embedding_model
from financial_rag.vectorstore.qdrant import qdrant_client

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "evals/datasets/financial_policy_qa.json"
OUTPUT = ROOT / "evals/results/retrieval_overlap_diagnostic.json"

COLLECTIONS = {
    "baseline": "financial_policies_bge_large",
    "v2": "financial_policies_bge_large_v2",
}

TOP_K = 5
FOCUS_IDS = {"FP-002", "FP-003"}


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def retrieve(collection, question):
    vector = embedding_model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    result = qdrant_client.query_points(
        collection_name=collection,
        query=vector,
        limit=TOP_K,
        with_payload=True,
    )

    chunks = []

    for point in result.points:
        payload = point.payload or {}

        chunks.append({
            "document": payload.get("document"),
            "section": payload.get("section"),
            "chunk_id": payload.get("chunk_id"),
            "score": float(point.score) if point.score is not None else None,
            "text": payload.get("text", ""),
        })

    return chunks


def chunk_key(chunk):
    return normalize(chunk["text"])


def section_key(chunk):
    return (
        normalize(chunk["document"]),
        normalize(chunk["section"]),
    )


def overlap_metrics(baseline, v2):
    baseline_chunks = {chunk_key(c) for c in baseline}
    v2_chunks = {chunk_key(c) for c in v2}

    exact_intersection = baseline_chunks & v2_chunks
    exact_union = baseline_chunks | v2_chunks

    baseline_sections = {section_key(c) for c in baseline}
    v2_sections = {section_key(c) for c in v2}

    section_intersection = baseline_sections & v2_sections
    section_union = baseline_sections | v2_sections

    return {
        "exact_chunk_overlap_count": len(exact_intersection),
        "exact_chunk_jaccard": (
            len(exact_intersection) / len(exact_union)
            if exact_union else 1.0
        ),
        "shared_sections": len(section_intersection),
        "section_jaccard": (
            len(section_intersection) / len(section_union)
            if section_union else 1.0
        ),
    }


def main():
    with DATASET.open() as f:
        questions = json.load(f)

    report = {
        "top_k": TOP_K,
        "overlap_definition": {
            "exact_chunk": "Exact match after whitespace normalization.",
            "section": "Exact normalized document + section match.",
        },
        "questions": {},
    }

    exact_overlaps = []
    section_overlaps = []

    for index, question in enumerate(questions, start=1):
        baseline = retrieve(
            COLLECTIONS["baseline"],
            question["question"],
        )
        v2 = retrieve(
            COLLECTIONS["v2"],
            question["question"],
        )

        metrics = overlap_metrics(baseline, v2)

        exact_overlaps.append(metrics["exact_chunk_jaccard"])
        section_overlaps.append(metrics["section_jaccard"])

        entry = {
            "question": question["question"],
            "overlap": metrics,
        }

        if question["id"] in FOCUS_IDS:
            entry["baseline_chunks"] = baseline
            entry["v2_chunks"] = v2

        report["questions"][question["id"]] = entry

        print(
            f"[{index:02d}/{len(questions)}] {question['id']} "
            f"| Exact overlap={metrics['exact_chunk_overlap_count']}/5 "
            f"| Chunk Jaccard={metrics['exact_chunk_jaccard']:.2f} "
            f"| Section Jaccard={metrics['section_jaccard']:.2f}"
        )

    report["summary"] = {
        "mean_exact_chunk_jaccard": mean(exact_overlaps),
        "mean_section_jaccard": mean(section_overlaps),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n========== OVERLAP SUMMARY ==========")
    print(
        "Mean exact chunk Jaccard:",
        f"{report['summary']['mean_exact_chunk_jaccard']:.4f}",
    )
    print(
        "Mean section Jaccard:",
        f"{report['summary']['mean_section_jaccard']:.4f}",
    )

    for question_id in sorted(FOCUS_IDS):
        entry = report["questions"][question_id]

        print(f"\n========== {question_id} ==========")
        print(entry["question"])

        for label in ("baseline_chunks", "v2_chunks"):
            print(f"\n--- {label.upper()} ---")

            for chunk in entry[label]:
                print(
                    f"\nRank {chunk['chunk_id']} "
                    f"| Score={chunk['score']:.4f} "
                    f"| {chunk['document']} "
                    f"| {chunk['section']}"
                )
                print(chunk["text"][:350].replace("\n", " "))

    print(f"\nDetailed report saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
