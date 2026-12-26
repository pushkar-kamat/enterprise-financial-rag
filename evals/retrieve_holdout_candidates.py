import json
from pathlib import Path

from financial_rag.embeddings.model import embedding_model
from financial_rag.vectorstore.qdrant import qdrant_client


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "evals/datasets/retrieval_holdout_v1.json"

REPORT_PATH = (
    ROOT / "evals/results/retrieval_holdout_candidates_v1.json"
)

QUEUE_PATH = (
    ROOT / "evals/datasets/retrieval_holdout_grading_queue_v1.json"
)

COLLECTION_NAME = "financial_policies_bge_large"
TOP_K = 50


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation: never overwrite an existing experiment.
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def candidate_identity(candidate):
    return (
        candidate["document"],
        candidate["section"],
        str(candidate["chunk_id"]),
    )


def retrieve_candidates(question):
    embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding,
        limit=TOP_K,
        with_payload=True,
    )

    candidates = []
    seen = set()

    for rank, point in enumerate(result.points, start=1):
        payload = point.payload or {}

        required = ("document", "section", "chunk_id", "text")
        missing = [
            field for field in required
            if payload.get(field) is None
        ]

        # Document, chunk ID and text are essential.
        # Missing section metadata is preserved explicitly rather
        # than dropping the candidate or changing its rank.
        essential_missing = [
            field for field in ("document", "chunk_id", "text")
            if payload.get(field) is None
        ]

        if essential_missing:
            raise ValueError(
                f"Missing essential payload fields at rank {rank}: "
                f"{essential_missing}"
            )

        candidate = {
            "document": payload["document"],
            "section": (
                payload["section"]
                if payload.get("section") is not None
                else "__MISSING_SECTION_METADATA__"
            ),
            "chunk_id": payload["chunk_id"],
            "text": payload["text"],
            "dense_rank": rank,
            "dense_score": point.score,
            "metadata_complete": not missing,
            "missing_metadata_fields": missing,
            "relevance_grade": None,
            "reason": "",
        }

        identity = candidate_identity(candidate)

        if identity in seen:
            raise ValueError(
                f"Duplicate candidate identity: {identity}"
            )

        seen.add(identity)
        candidates.append(candidate)

    return candidates


def main():
    dataset = load_json(INPUT_PATH)
    questions = dataset["questions"]

    if len(questions) != 24:
        raise ValueError(
            f"Expected 24 holdout questions, found {len(questions)}"
        )

    if REPORT_PATH.exists() or QUEUE_PATH.exists():
        raise FileExistsError(
            "Output already exists. Refusing to overwrite:\n"
            f"{REPORT_PATH}\n{QUEUE_PATH}"
        )

    report_questions = []
    queue_questions = []

    total_candidates = 0
    questions_below_50 = []

    print("=" * 65)
    print("INDEPENDENT HOLDOUT DENSE RETRIEVAL")
    print("=" * 65)

    for index, question in enumerate(questions, start=1):
        qid = question["id"]
        query = question["question"]

        candidates = retrieve_candidates(query)

        if len(candidates) < TOP_K:
            questions_below_50.append(qid)

        total_candidates += len(candidates)

        report_questions.append({
            "id": qid,
            "question": query,
            "source_sections": question["source_sections"],
            "candidate_count": len(candidates),
            "all_candidates": candidates,
        })

        queue_questions.append({
            "id": qid,
            "question": query,
            "chunks": [
                {
                    **candidate,
                    "relevance_grade": None,
                    "reason": "",
                }
                for candidate in candidates
            ],
        })

        print(
            f"{index:02d}/24 | {qid} | "
            f"candidates={len(candidates)}"
        )

    report = {
        "metadata": {
            "version": "1.0",
            "purpose": (
                "Independent holdout dense retrieval candidate pool "
                "for manual evidence relevance grading"
            ),
            "dataset": INPUT_PATH.name,
            "collection": COLLECTION_NAME,
            "retrieval_method": "dense",
            "candidate_depth": TOP_K,
            "question_count": len(questions),
            "total_candidates": total_candidates,
            "gold_evidence_assigned": False,
            "reranker_used": False,
        },
        "questions": report_questions,
    }

    queue = {
        "metadata": {
            "version": "1.0",
            "purpose": (
                "Manual relevance grading queue for independent "
                "holdout retrieval candidates"
            ),
            "source_report": REPORT_PATH.name,
            "grading_scale": {
                "0": "Not relevant",
                "1": "Partially relevant or supporting context",
                "2": "Direct evidence answering the question",
            },
            "question_count": len(queue_questions),
            "candidate_count": total_candidates,
        },
        "questions": queue_questions,
    }

    write_json_new(REPORT_PATH, report)

    try:
        write_json_new(QUEUE_PATH, queue)
    except Exception:
        REPORT_PATH.unlink(missing_ok=True)
        raise

    print("\n" + "=" * 65)
    print("HOLDOUT RETRIEVAL COMPLETE")
    print("=" * 65)
    print(f"Questions:             {len(questions)}")
    print(f"Total candidates:      {total_candidates}")
    print(f"Expected candidates:   {len(questions) * TOP_K}")
    print(f"Below Top-50:          {questions_below_50}")
    print(f"\nRetrieval report:      {REPORT_PATH.relative_to(ROOT)}")
    print(f"Manual grading queue:  {QUEUE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
