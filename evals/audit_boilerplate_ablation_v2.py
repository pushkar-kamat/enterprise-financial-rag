import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals/results"

ABLATION_PATH = RESULTS / "retrieval_holdout_boilerplate_ablation_v2.json"
CANDIDATES_PATH = RESULTS / "retrieval_holdout_candidates_v1.json"
OUTPUT_PATH = RESULTS / "boilerplate_ranking_audit_v2.json"

TARGET_QUESTIONS = [
    "HO-001",
    "HO-004",
    "HO-007",
    "HO-015",
    "HO-020",
    "HO-021",
    "HO-024",
]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def chunk_key(chunk):
    return (
        chunk["document"],
        chunk["section"],
        chunk["chunk_id"],
    )


def score(chunk):
    return float(chunk["cross_encoder_score"])


def grade(chunk):
    return int(chunk["relevance_grade"])


def build_rank_lookup(top5):
    return {chunk_key(chunk): chunk for chunk in top5}


def describe_chunk(chunk, status, other=None, source=None):
    result = {
        "rank": chunk["rank"],
        "status": status,
        "document": chunk["document"],
        "section": chunk["section"],
        "chunk_id": chunk["chunk_id"],
        "dense_rank": chunk["dense_rank"],
        "relevance_grade": grade(chunk),
        "cross_encoder_score": score(chunk),
        "text": source["text"] if source else None,
    }

    if other is not None:
        result["other_rank"] = other["rank"]
        result["rank_change"] = other["rank"] - chunk["rank"]
        result["other_cross_encoder_score"] = score(other)
        result["score_change"] = round(score(other) - score(chunk), 6)

    return result


def audit_question(qid, original, v2, candidates):
    before = original[qid]
    after = v2[qid]

    before_top = build_rank_lookup(before["top5"])
    after_top = build_rank_lookup(after["top5"])

    before_keys = set(before_top)
    after_keys = set(after_top)

    retained = before_keys & after_keys
    entered = after_keys - before_keys
    exited = before_keys - after_keys

    original_grade_sum = sum(grade(chunk) for chunk in before_top.values())
    v2_grade_sum = sum(grade(chunk) for chunk in after_top.values())

    record = {
        "question_id": qid,
        "question": before["question"],
        "original_ndcg": before["metrics"]["ndcg_at_5"],
        "v2_ndcg": after["metrics"]["ndcg_at_5"],
        "ndcg_delta": round(
            after["metrics"]["ndcg_at_5"] - before["metrics"]["ndcg_at_5"],
            6,
        ),
        "top5_overlap": len(retained),
        "entered_count": len(entered),
        "exited_count": len(exited),
        "original_top5_grade_sum": original_grade_sum,
        "v2_top5_grade_sum": v2_grade_sum,
        "top5_grade_sum_delta": v2_grade_sum - original_grade_sum,
        "original_top5": [],
        "v2_top5": [],
        "retained_chunks": [],
        "entered_chunks": [],
        "exited_chunks": [],
        "diagnostics": {},
    }

    for variant, current, other in [
        ("original_top5", before_top, after_top),
        ("v2_top5", after_top, before_top),
    ]:
        for key, chunk in sorted(
            current.items(),
            key=lambda item: item[1]["rank"],
        ):
            if key in other:
                status = "RETAINED"
            elif variant == "original_top5":
                status = "EXITED"
            else:
                status = "ENTERED"

            item = describe_chunk(chunk, status, source=candidates[key])
            record[variant].append(item)

    for key in sorted(
        retained,
        key=lambda k: before_top[k]["rank"],
    ):
        record["retained_chunks"].append(
            describe_chunk(
                before_top[key],
                "RETAINED",
                after_top[key],
                candidates[key],
            )
        )

    for key in sorted(
        entered,
        key=lambda k: after_top[k]["rank"],
    ):
        record["entered_chunks"].append(
            describe_chunk(after_top[key], "ENTERED", source=candidates[key])
        )

    for key in sorted(
        exited,
        key=lambda k: before_top[k]["rank"],
    ):
        record["exited_chunks"].append(
            describe_chunk(before_top[key], "EXITED", source=candidates[key])
        )

    # Identify potentially important ranking changes.
    displaced_grade2 = [
        item for item in record["exited_chunks"] if item["relevance_grade"] == 2
    ]

    incoming_grade0 = [
        item for item in record["entered_chunks"] if item["relevance_grade"] == 0
    ]

    incoming_grade2 = [
        item for item in record["entered_chunks"] if item["relevance_grade"] == 2
    ]

    record["diagnostics"] = {
        "grade2_chunks_displaced": len(displaced_grade2),
        "grade0_chunks_entering": len(incoming_grade0),
        "grade2_chunks_entering": len(incoming_grade2),
        "potential_relevance_regression": bool(displaced_grade2 or incoming_grade0),
        "displaced_grade2_chunk_ids": [item["chunk_id"] for item in displaced_grade2],
        "incoming_grade0_chunk_ids": [item["chunk_id"] for item in incoming_grade0],
    }

    return record


def print_question(record):
    print("\n" + "=" * 85)
    print(record["question_id"])
    print(record["question"])
    print("=" * 85)

    print(
        f"Original nDCG: {record['original_ndcg']:.4f} | "
        f"V2 nDCG: {record['v2_ndcg']:.4f} | "
        f"Delta: {record['ndcg_delta']:+.4f}"
    )

    print(
        f"Top-5 overlap: {record['top5_overlap']}/5 | "
        f"Entered: {record['entered_count']} | "
        f"Exited: {record['exited_count']}"
    )

    print(
        f"Grade sum: {record['original_top5_grade_sum']} -> "
        f"{record['v2_top5_grade_sum']} "
        f"({record['top5_grade_sum_delta']:+d})"
    )

    for title, items in [
        ("ORIGINAL TOP 5", record["original_top5"]),
        ("V2 TOP 5", record["v2_top5"]),
    ]:
        print(f"\n--- {title} ---")

        for item in items:
            print(
                f"Rank {item['rank']} | "
                f"Grade {item['relevance_grade']} | "
                f"Score {item['cross_encoder_score']:.4f} | "
                f"{item['status']}"
            )
            print(
                f"  {item['document']} | {item['section']} | Chunk {item['chunk_id']}"
            )

    print("\n--- ENTERED CHUNKS ---")
    if not record["entered_chunks"]:
        print("None")
    for item in record["entered_chunks"]:
        print(
            f"Grade {item['relevance_grade']} | "
            f"V2 rank {item['rank']} | "
            f"Score {item['cross_encoder_score']:.4f} | "
            f"Chunk {item['chunk_id']}"
        )
        print(f"  {item['section']}")

    print("\n--- EXITED CHUNKS ---")
    if not record["exited_chunks"]:
        print("None")
    for item in record["exited_chunks"]:
        print(
            f"Grade {item['relevance_grade']} | "
            f"Original rank {item['rank']} | "
            f"Score {item['cross_encoder_score']:.4f} | "
            f"Chunk {item['chunk_id']}"
        )
        print(f"  {item['section']}")

    print("\n--- DIAGNOSTICS ---")
    print(f"Grade-2 displaced: {record['diagnostics']['grade2_chunks_displaced']}")
    print(f"Grade-0 entering: {record['diagnostics']['grade0_chunks_entering']}")
    print(f"Grade-2 entering: {record['diagnostics']['grade2_chunks_entering']}")


def main():
    ablation = load_json(ABLATION_PATH)
    candidates = load_json(CANDIDATES_PATH)

    if "original_text" not in ablation or "cleaned_text" not in ablation:
        raise ValueError(
            "Unexpected ablation schema. Expected original_text "
            "and cleaned_text sections."
        )

    original = {q["question_id"]: q for q in ablation["original_text"]["per_question"]}

    v2 = {q["question_id"]: q for q in ablation["cleaned_text"]["per_question"]}

    candidate_lookup = {
        q["id"]: {chunk_key(c): c for c in q["all_candidates"]}
        for q in candidates["questions"]
    }

    audit = []

    for qid in TARGET_QUESTIONS:
        for dataset_name, dataset in [
            ("original", original),
            ("V2", v2),
            ("candidate", candidate_lookup),
        ]:
            if qid not in dataset:
                raise KeyError(f"{qid} missing from {dataset_name} dataset")

        record = audit_question(
            qid,
            original,
            v2,
            candidate_lookup[qid],
        )

        # Verify all ranked chunks exist in the original candidate pool.
        for variant in ["original_top5", "v2_top5"]:
            for item in record[variant]:
                key = (
                    item["document"],
                    item["section"],
                    item["chunk_id"],
                )

                if key not in candidate_lookup[qid]:
                    raise ValueError(
                        f"Ranked chunk missing from candidate pool: {qid} {key}"
                    )

        print_question(record)
        audit.append(record)

    output = {
        "experiment": "boilerplate_ranking_audit_v2",
        "source_ablation": str(ABLATION_PATH.name),
        "target_questions": TARGET_QUESTIONS,
        "questions": audit,
        "summary": {
            "questions_audited": len(audit),
            "total_entered": sum(q["entered_count"] for q in audit),
            "total_exited": sum(q["exited_count"] for q in audit),
            "questions_with_grade2_displacement": [
                q["question_id"]
                for q in audit
                if q["diagnostics"]["grade2_chunks_displaced"] > 0
            ],
            "questions_with_grade0_entry": [
                q["question_id"]
                for q in audit
                if q["diagnostics"]["grade0_chunks_entering"] > 0
            ],
        },
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 85)
    print("AUDIT SUMMARY")
    print("=" * 85)
    print(f"Questions audited: {len(audit)}")
    print(f"Total chunks entered: {output['summary']['total_entered']}")
    print(f"Total chunks exited: {output['summary']['total_exited']}")
    print(
        "Grade-2 displacement:",
        output["summary"]["questions_with_grade2_displacement"],
    )
    print(
        "Grade-0 entry:",
        output["summary"]["questions_with_grade0_entry"],
    )
    print(f"\nSaved: {OUTPUT_PATH}")

    # ---------------------------------------------------------
    # Extract actual text for chunks involved in membership changes
    # ---------------------------------------------------------

    targets = {
        "HO-004": [
            (
                "01_Credit_Risk_Policy_CRP-001_v2.0.docx",
                "9. DTI, FOIR and Existing Obligations",
                28,
            ),
            (
                "04_Loan_Origination_Policy_LOP-002_v2.3.docx",
                "14. Manual Underwriting",
                43,
            ),
        ],
        "HO-021": [
            (
                "04_Loan_Origination_Policy_LOP-002_v2.3.docx",
                "14. Manual Underwriting",
                43,
            ),
            (
                "01_Credit_Risk_Policy_CRP-001_v2.0.docx",
                "7. Credit Bureau and Credit Score Requirements",
                23,
            ),
        ],
        "HO-024": [
            (
                "04_Loan_Origination_Policy_LOP-002_v2.3.docx",
                "17. Amended Applications and Exceptions",
                52,
            ),
            (
                "01_Credit_Risk_Policy_CRP-001_v2.0.docx",
                "14. Credit Exceptions, Overrides and Manual Underwriting > Records and control evidence",
                45,
            ),
        ],
    }

    print("\n\n" + "=" * 100)
    print("CHUNK TEXT EXTRACTION")
    print("=" * 100)

    for question_id, chunks in targets.items():
        print("\n" + "=" * 100)
        print(f"QUESTION: {question_id}")
        print("=" * 100)

        for document, section, chunk_id in chunks:
            key = (document, section, chunk_id)
            candidate = candidate_lookup[question_id].get(key)

            print(f"\n--- {document} ---")
            print(f"Section: {section}")
            print(f"Chunk ID: {chunk_id}")

            if candidate is None:
                print("NOT FOUND IN CANDIDATE POOL")
            else:
                print("\nTEXT:")
                print(candidate.get("text", "TEXT FIELD MISSING"))


if __name__ == "__main__":
    main()
