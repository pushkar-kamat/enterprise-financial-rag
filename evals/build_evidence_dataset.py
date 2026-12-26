import json
from pathlib import Path

REPORT_PATH = Path("evals/results/rerank_comparison.json")
OUTPUT_PATH = Path("evals/datasets/evidence_relevance_v1.json")

TARGETS = {
    "FP-001",
    "FP-004",
    "FP-007",
    "FP-008",
}


def main():
    report = json.loads(REPORT_PATH.read_text())

    dataset = []

    for question in report["questions"]:
        if question["id"] not in TARGETS:
            continue

        unique_chunks = {}

        for ranking in ("dense_top5", "reranked_top5"):
            for chunk in question[ranking]:
                key = (
                    chunk["document"],
                    chunk["chunk_id"],
                )

                if key not in unique_chunks:
                    unique_chunks[key] = {
                        "document": chunk["document"],
                        "section": chunk["section"],
                        "chunk_id": chunk["chunk_id"],
                        "relevance_grade": None,
                        "reason": "",
                    }

        dataset.append({
            "id": question["id"],
            "question": question["question"],
            "chunks": list(unique_chunks.values()),
        })

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Dataset already exists: {OUTPUT_PATH}"
        )

    OUTPUT_PATH.write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False)
    )

    print(f"Dataset saved: {OUTPUT_PATH}")
    print(f"Questions: {len(dataset)}")

    for item in dataset:
        print(f"{item['id']}: {len(item['chunks'])} unique chunks")


if __name__ == "__main__":
    main()