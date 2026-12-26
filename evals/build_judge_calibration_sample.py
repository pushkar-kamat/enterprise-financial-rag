import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "evals/results/retrieval_holdout_grading_report_v1.json"
)

REVIEW_PATH = (
    ROOT / "evals/datasets/judge_calibration_review_v1.json"
)

KEY_PATH = (
    ROOT / "evals/results/judge_calibration_key_v1.json"
)

SEED = 42
SAMPLES_PER_GRADE = 40


def main():
    report = json.loads(INPUT_PATH.read_text())

    rng = random.Random(SEED)
    groups = defaultdict(list)

    for question in report["questions"]:
        for chunk in question["chunks"]:
            if chunk["grading_status"] != "success":
                continue

            grade = chunk["relevance_grade"]

            groups[grade].append({
                "question_id": question["id"],
                "question": question["question"],
                "chunk": chunk,
            })

    review = []
    answer_key = []

    for grade in [0, 1, 2]:
        candidates = groups[grade]

        if len(candidates) < SAMPLES_PER_GRADE:
            raise ValueError(
                f"Not enough candidates for grade {grade}"
            )

        selected = rng.sample(candidates, SAMPLES_PER_GRADE)
        review.extend(selected)

    # Shuffle to prevent grade-based ordering.
    rng.shuffle(review)

    review_rows = []

    for index, item in enumerate(review, start=1):
        review_id = f"CAL-{index:03d}"
        chunk = item["chunk"]

        review_rows.append({
            "review_id": review_id,
            "question_id": item["question_id"],
            "question": item["question"],
            "document": chunk.get("document"),
            "section": chunk.get("section"),
            "chunk_id": chunk.get("chunk_id"),
            "text": chunk.get("text"),
            "human_grade": None,
            "human_reason": "",
        })

        answer_key.append({
            "review_id": review_id,
            "question_id": item["question_id"],
            "document": chunk.get("document"),
            "section": chunk.get("section"),
            "chunk_id": chunk.get("chunk_id"),
            "llm_grade": chunk["relevance_grade"],
            "llm_reason": chunk.get("reason"),
        })

    REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Avoid overwriting existing human annotations.
    if REVIEW_PATH.exists() or KEY_PATH.exists():
        raise FileExistsError(
            "Calibration files already exist. "
            "Not overwriting them."
        )

    REVIEW_PATH.write_text(
        json.dumps(review_rows, indent=2, ensure_ascii=False)
    )

    KEY_PATH.write_text(
        json.dumps(answer_key, indent=2, ensure_ascii=False)
    )

    print("=" * 55)
    print("JUDGE CALIBRATION SAMPLE CREATED")
    print("=" * 55)
    print(f"Random seed: {SEED}")

    for grade in [0, 1, 2]:
        print(
            f"Grade {grade}: "
            f"{SAMPLES_PER_GRADE} sampled "
            f"from {len(groups[grade])}"
        )

    print(f"Total samples: {len(review_rows)}")
    print(f"Questions covered: "
          f"{len(set(r['question_id'] for r in review_rows))}")
    print(f"Review file: {REVIEW_PATH.relative_to(ROOT)}")
    print(f"Answer key: {KEY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()