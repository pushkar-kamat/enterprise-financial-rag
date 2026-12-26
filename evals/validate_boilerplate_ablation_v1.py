import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "ablation": ROOT / "evals/results/retrieval_holdout_boilerplate_ablation_v1.json",
    "candidates": ROOT / "evals/results/retrieval_holdout_candidates_v1.json",
    "grades": ROOT / "evals/results/retrieval_holdout_grading_report_v1.json",
}


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ablation = load(FILES["ablation"])
    candidates = load(FILES["candidates"])
    grades = load(FILES["grades"])

    # Build authoritative candidate and grade lookups.
    candidate_lookup = {}
    for question in candidates["questions"]:
        qid = question["id"]
        for chunk in question["all_candidates"]:
            key = (qid, chunk["document"], chunk["section"], chunk["chunk_id"])
            candidate_lookup[key] = chunk

    grade_lookup = {}
    for question in grades["questions"]:
        qid = question["id"]
        for chunk in question["chunks"]:
            key = (qid, chunk["document"], chunk["section"], chunk["chunk_id"])
            grade_lookup[key] = chunk["relevance_grade"]

    print("=" * 70)
    print("ABLATION DATA INTEGRITY CHECK")
    print("=" * 70)

    for variant in ["original_text", "cleaned_text"]:
        print(f"\n{variant}")

        seen = set()
        errors = 0

        for question in ablation[variant]["per_question"]:
            qid = question["question_id"]

            for chunk in question["top5"]:
                key = (
                    qid,
                    chunk["document"],
                    chunk["section"],
                    chunk["chunk_id"],
                )

                if key in seen:
                    print("DUPLICATE:", key)
                    errors += 1
                seen.add(key)

                expected_grade = grade_lookup.get(key)
                if expected_grade is None:
                    print("MISSING GRADE:", key)
                    errors += 1
                elif expected_grade != chunk["relevance_grade"]:
                    print(
                        "GRADE MISMATCH:",
                        key,
                        "stored=",
                        chunk["relevance_grade"],
                        "expected=",
                        expected_grade,
                    )
                    errors += 1

                if key not in candidate_lookup:
                    print("MISSING CANDIDATE:", key)
                    errors += 1

        print("Top-five records checked:", len(seen))
        print("Integrity errors:", errors)

    # Compare grades for matching identifiers across variants.
    original = ablation["original_text"]["per_question"]
    cleaned = ablation["cleaned_text"]["per_question"]

    def index_top5(items):
        result = {}
        for question in items:
            qid = question["question_id"]
            for chunk in question["top5"]:
                key = (
                    qid,
                    chunk["document"],
                    chunk["section"],
                    chunk["chunk_id"],
                )
                result[key] = chunk["relevance_grade"]
        return result

    a = index_top5(original)
    b = index_top5(cleaned)

    mismatches = []
    for key in set(a) & set(b):
        if a[key] != b[key]:
            mismatches.append((key, a[key], b[key]))

    print("\nCross-variant grade mismatches:", len(mismatches))
    for item in mismatches:
        print(item)


if __name__ == "__main__":
    main()
