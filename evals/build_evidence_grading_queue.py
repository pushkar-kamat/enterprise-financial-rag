import json
from pathlib import Path

REPORT_PATH = Path("evals/results/rerank_comparison.json")
GRADED_PATH = Path("evals/datasets/evidence_relevance_v2.json")
OUTPUT_PATH = Path("evals/datasets/evidence_relevance_v3_pending.json")


def chunk_key(chunk):
    return (
        chunk["document"],
        str(chunk["chunk_id"]),
    )


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def main():
    report = load_json(REPORT_PATH)
    graded = load_json(GRADED_PATH)

    # Index existing judgments separately for each question.
    existing = {}

    for question in graded:
        qid = question["id"]
        existing[qid] = set()

        for chunk in question["chunks"]:
            key = chunk_key(chunk)

            if key in existing[qid]:
                raise ValueError(
                    f"Duplicate existing judgment: {qid}, {key}"
                )

            existing[qid].add(key)

    report_questions = {
        question["id"]: question
        for question in report["questions"]
    }

    if set(report_questions) != set(existing):
        raise ValueError(
            "Question IDs differ between reranker report and graded dataset."
        )

    pending = []
    total_candidates = 0
    total_existing = 0
    total_pending = 0

    for qid, question in report_questions.items():
        pending_chunks = []
        seen = set()

        for candidate in question["all_candidates"]:
            total_candidates += 1
            key = chunk_key(candidate)

            if key in seen:
                raise ValueError(
                    f"Duplicate candidate in report: {qid}, {key}"
                )
            seen.add(key)

            if key in existing[qid]:
                total_existing += 1
                continue

            text = candidate.get("text", "").strip()

            if not text:
                raise ValueError(
                    f"Missing candidate text: {qid}, {key}"
                )

            pending_chunks.append({
                "document": candidate["document"],
                "section": candidate.get("section", ""),
                "chunk_id": candidate["chunk_id"],
                "text": text,
                "dense_rank": candidate.get("dense_rank"),
                "reranked_rank": candidate.get("reranked_rank"),
                "dense_score": candidate.get("dense_score"),
                "reranker_score": candidate.get("reranker_score"),
                "relevance_grade": None,
                "reason": "",
            })

        if pending_chunks:
            # Keep candidates in dense retrieval order for easier review.
            pending_chunks.sort(
                key=lambda c: (
                    c["dense_rank"]
                    if c["dense_rank"] is not None
                    else float("inf")
                )
            )

            pending.append({
                "id": qid,
                "question": question["question"],
                "chunks": pending_chunks,
            })

            total_pending += len(pending_chunks)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(pending, f, indent=2, ensure_ascii=False)

    print("=" * 55)
    print("EVIDENCE GRADING QUEUE CREATED")
    print("=" * 55)
    print(f"Questions:                  {len(report_questions)}")
    print(f"Total candidates:           {total_candidates}")
    print(f"Already judged:             {total_existing}")
    print(f"Pending judgments:          {total_pending}")
    print(f"Questions with pending:     {len(pending)}")
    print(f"\nSaved to: {OUTPUT_PATH}")

    print("\nPending chunks per question:")
    for question in pending:
        print(f"  {question['id']}: {len(question['chunks'])}")


if __name__ == "__main__":
    main()
