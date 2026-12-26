import json
from pathlib import Path

INPUT_PATH = Path(
    "evals/datasets/evidence_relevance_v1.json"
)

OUTPUT_PATH = Path(
    "evals/datasets/evidence_relevance_graded_v1.json"
)

GRADES = {
    "FP-001": {
        29: 0,
        20: 0,
        28: 2,
        72: 2,
        19: 2,
        70: 1,
        73: 2,
    },
    "FP-004": {
        29: 1,
        20: 2,
        14: 0,
        28: 1,
        19: 2,
        72: 1,
    },
    "FP-007": {
        73: 2,
        62: 2,
        61: 1,
        70: 1,
        74: 2,
        47: 2,
    },
    "FP-008": {
        62: 2,
        73: 2,
        46: 1,
        47: 2,
        61: 1,
        59: 1,
        74: 2,
        66: 2,
    },
}


def main():
    dataset = json.loads(INPUT_PATH.read_text())

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Dataset already exists: {OUTPUT_PATH}"
        )

    for question in dataset:
        question_id = question["id"]
        grades = GRADES[question_id]

        for chunk in question["chunks"]:
            chunk_id = chunk["chunk_id"]

            if chunk_id not in grades:
                raise ValueError(
                    f"Missing grade: {question_id}/{chunk_id}"
                )

            chunk["relevance_grade"] = grades[chunk_id]

    OUTPUT_PATH.write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False)
    )

    print(f"Graded dataset saved: {OUTPUT_PATH}")

    for question in dataset:
        print(
            f"{question['id']}: "
            f"{len(question['chunks'])} chunks graded"
        )


if __name__ == "__main__":
    main()