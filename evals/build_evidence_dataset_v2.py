
import json
from pathlib import Path

REPORT_PATH = Path("evals/results/rerank_comparison.json")
REVIEWED_PATH = Path("evals/datasets/evidence_relevance_graded_v1.json")
OUTPUT_PATH = Path("evals/datasets/evidence_relevance_v2.json")


def chunk_key(chunk):
    return (
        chunk["document"],
        str(chunk["chunk_id"]),
    )


def main():
    report = json.loads(REPORT_PATH.read_text())
    reviewed = json.loads(REVIEWED_PATH.read_text())

    # Preserve existing human-reviewed grades.
    reviewed_lookup = {}

    for question in reviewed:
        for chunk in question["chunks"]:
            reviewed_lookup[
                (question["id"], *chunk_key(chunk))
            ] = chunk

    dataset = []

    for question in report["questions"]:
        unique_chunks = {}

        for ranking in ("dense_top5", "reranked_top5"):
            for chunk in question[ranking]:
                key = chunk_key(chunk)

                if key not in unique_chunks:
                    previous = reviewed_lookup.get(
                        (question["id"], *key)
                    )

                    unique_chunks[key] = {
                        "document": chunk["document"],
                        "section": chunk["section"],
                        "chunk_id": chunk["chunk_id"],
                        "relevance_grade": (
                            previous["relevance_grade"]
                            if previous else None
                        ),
                        "reason": (
                            previous.get("reason", "")
                            if previous else ""
                        ),
                    }

        dataset.append({
            "id": question["id"],
            "question": question["question"],
            "chunks": list(unique_chunks.values()),
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Dataset already exists: {OUTPUT_PATH}"
        )

    OUTPUT_PATH.write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False)
    )

    print(f"Dataset saved: {OUTPUT_PATH}")
    print(f"Questions: {len(dataset)}")

    total = 0
    reviewed_count = 0

    for question in dataset:
        count = len(question["chunks"])
        graded = sum(
            c["relevance_grade"] is not None
            for c in question["chunks"]
        )

        total += count
        reviewed_count += graded

        print(
            f"{question['id']}: "
            f"{count} candidates, {graded} already graded"
        )

    print(f"\nTotal candidate chunks: {total}")
    print(f"Previously reviewed judgments preserved: {reviewed_count}")


if __name__ == "__main__":
    main()