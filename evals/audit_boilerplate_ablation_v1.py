import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "evals/results"

ABLATION_PATH = RESULTS / "retrieval_holdout_boilerplate_ablation_v1.json"

CANDIDATES_PATH = RESULTS / "retrieval_holdout_candidates_v1.json"

OUTPUT_PATH = RESULTS / "boilerplate_ranking_audit_v1.json"

TARGET_QUESTIONS = [
    "HO-001",
    "HO-012",
    "HO-010",
    "HO-011",
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def chunk_key(chunk):
    return (
        chunk["document"],
        chunk["section"],
        chunk["chunk_id"],
    )


def main():
    ablation = load_json(ABLATION_PATH)
    candidates = load_json(CANDIDATES_PATH)

    original = {q["question_id"]: q for q in ablation["original_text"]["per_question"]}

    cleaned = {q["question_id"]: q for q in ablation["cleaned_text"]["per_question"]}

    candidate_lookup = {
        q["id"]: {chunk_key(c): c for c in q["all_candidates"]}
        for q in candidates["questions"]
    }

    audit = []

    for qid in TARGET_QUESTIONS:
        before = original[qid]
        after = cleaned[qid]

        chunks = candidate_lookup[qid]

        before_top = {chunk_key(c): c for c in before["top5"]}

        after_top = {chunk_key(c): c for c in after["top5"]}

        before_keys = set(before_top)
        after_keys = set(after_top)

        entered = after_keys - before_keys
        exited = before_keys - after_keys

        print("\n" + "=" * 75)
        print(qid)
        print(before["question"])
        print("=" * 75)

        print(f"Original nDCG: {before['metrics']['ndcg_at_5']:.4f}")

        print(f"Cleaned nDCG:  {after['metrics']['ndcg_at_5']:.4f}")

        print(f"Entered top 5: {len(entered)}")
        print(f"Exited top 5:  {len(exited)}")

        record = {
            "question_id": qid,
            "question": before["question"],
            "original_metrics": before["metrics"],
            "cleaned_metrics": after["metrics"],
            "original_top5": [],
            "cleaned_top5": [],
        }

        for variant, top, other_top in [
            ("original_top5", before_top, after_top),
            ("cleaned_top5", after_top, before_top),
        ]:
            print(f"\n--- {variant.upper()} ---")

            ranked = sorted(
                top.items(),
                key=lambda item: item[1]["rank"],
            )

            for key, ranking in ranked:
                source = chunks[key]

                status = (
                    "RETAINED"
                    if key in other_top
                    else "EXITED"
                    if variant == "original_top5"
                    else "ENTERED"
                )

                item = {
                    "rank": ranking["rank"],
                    "status": status,
                    "document": ranking["document"],
                    "section": ranking["section"],
                    "chunk_id": ranking["chunk_id"],
                    "dense_rank": ranking["dense_rank"],
                    "relevance_grade": ranking["relevance_grade"],
                    "cross_encoder_score": (ranking["cross_encoder_score"]),
                    "text": source["text"],
                }

                record[variant].append(item)

                print(
                    f"Rank {item['rank']} | "
                    f"Grade {item['relevance_grade']} | "
                    f"Score {item['cross_encoder_score']:.4f} | "
                    f"{status}"
                )

                print(
                    f"  {item['document']} | "
                    f"{item['section']} | "
                    f"Chunk {item['chunk_id']}"
                )

        audit.append(record)

    output = {
        "experiment": "boilerplate_ranking_audit_v1",
        "questions": audit,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
