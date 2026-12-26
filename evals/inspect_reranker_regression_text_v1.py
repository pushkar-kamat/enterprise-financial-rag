
import json
from pathlib import Path

AUDIT_PATH = Path(
    "evals/results/retrieval_holdout_regression_audit_v1.json"
)

CANDIDATES_PATH = Path(
    "evals/results/retrieval_holdout_candidates_v1.json"
)

OUTPUT_PATH = Path(
    "evals/results/retrieval_holdout_regression_text_inspection_v1.json"
)

def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def key(chunk):
    return (
        chunk["document"],
        chunk["section"],
        chunk["chunk_id"],
    )


def main():
    audit = load_json(AUDIT_PATH)
    candidates = load_json(CANDIDATES_PATH)

    candidate_map = {
        q["id"]: q["all_candidates"]
        for q in candidates["questions"]
    }

    output = []

    for question in audit["questions"]:
        qid = question["question_id"]

        candidate_lookup = {
            key(chunk): chunk
            for chunk in candidate_map[qid]
        }

        print("\n" + "=" * 90)
        print(qid)
        print(question["question"])

        groups = [
            ("DENSE TOP-5", question["dense_top5"]),
            ("CROSSENCODER TOP-5", question["crossencoder_top5"]),
        ]

        question_output = {
            "question_id": qid,
            "question": question["question"],
            "dense_top5": [],
            "crossencoder_top5": [],
        }

        for group_name, chunks in groups:
            print("\n" + "-" * 90)
            print(group_name)

            destination = (
                question_output["dense_top5"]
                if group_name == "DENSE TOP-5"
                else question_output["crossencoder_top5"]
            )

            for rank, chunk in enumerate(chunks, 1):
                original = candidate_lookup.get(key(chunk))

                if original is None:
                    raise KeyError(
                        f"Missing candidate text: {qid} {key(chunk)}"
                    )

                record = {
                    **chunk,
                    "rank": rank,
                    "text": original["text"],
                }

                destination.append(record)

                print(
                    f"\nRank: {rank} | "
                    f"Grade: {chunk['relevance_grade']} | "
                    f"Section: {chunk['section']} | "
                    f"Chunk: {chunk['chunk_id']}"
                )

                print("TEXT:")
                print(original["text"])

        output.append(question_output)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print("TEXT INSPECTION COMPLETE")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
