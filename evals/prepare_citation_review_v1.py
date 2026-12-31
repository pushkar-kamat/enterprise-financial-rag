import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VERSIONS = ("paired_rag_v1", "paired_rag_v2")
STRATEGIES = ("dense", "reranked")

OUTPUT_DIR = ROOT / "evals/results/citation_evaluation_v1"
OUTPUT_PATH = OUTPUT_DIR / "citation_review_queue_v1.json"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    review_records = []

    for version in VERSIONS:
        for strategy in STRATEGIES:
            path = ROOT / "evals/results" / version / f"{strategy}_answers.json"

            records = load_json(path)

            for record in records:
                review_records.append(
                    {
                        "review_id": (f"{version}_{strategy}_{record['question_id']}"),
                        "version": version,
                        "strategy": strategy,
                        "question_id": record["question_id"],
                        "question": record["question"],
                        "answer": record["actual_answer"],
                        "sources": record["sources"],
                        "retrieval_context": record["retrieval_context"],
                        # Claim-level human-review fields
                        "claims": [],
                        # Answer-level assessment
                        "material_omissions": [],
                        "overall_assessment": None,
                        "overall_citation_coverage": None,
                        "overall_reference_validity": None,
                        "overall_citation_support": None,
                        "reviewer_notes": None,
                        "review_status": "pending",
                    }
                )

    expected_count = 4 * 20

    if len(review_records) != expected_count:
        raise ValueError(
            f"Expected {expected_count} records, got {len(review_records)}"
        )

    ids = [r["review_id"] for r in review_records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate review IDs found.")

    OUTPUT_PATH.write_text(
        json.dumps(review_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Review records: {len(review_records)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
