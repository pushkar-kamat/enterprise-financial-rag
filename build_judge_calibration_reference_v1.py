
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HUMAN_PATH = ROOT / "evals/results/judge_calibration_human_v1.json"
GEMINI_PATH = ROOT / "evals/results/judge_calibration_key_v1.json"
ADJUDICATED_PATH = ROOT / "evals/results/calibration/judge_calibration_adjudicated_v1.json"
REVIEW_PATH = ROOT / "evals/datasets/judge_calibration_review_v1.json"

OUTPUT_PATH = ROOT / "evals/results/calibration/judge_calibration_reference_v1.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


human = load_json(HUMAN_PATH)
gemini = load_json(GEMINI_PATH)
adjudicated_data = load_json(ADJUDICATED_PATH)

if not isinstance(human, dict):
    raise TypeError("Human dataset must be a dictionary.")

if not isinstance(gemini, list):
    raise TypeError("Gemini dataset must be a list.")

adjudicated = adjudicated_data.get("records")
if not isinstance(adjudicated, list):
    raise TypeError("Adjudicated dataset must contain a records list.")

# Optional source containing the original question and chunk text.
review_data = load_json(REVIEW_PATH) if REVIEW_PATH.exists() else []
if isinstance(review_data, list):
    review_by_id = {r["review_id"]: r for r in review_data}
elif isinstance(review_data, dict):
    review_by_id = {
        r["review_id"]: r
        for r in review_data.values()
        if isinstance(r, dict) and "review_id" in r
    }
else:
    review_by_id = {}

human_by_id = {
    record["review_id"]: record
    for record in human.values()
}

gemini_by_id = {
    record["review_id"]: record
    for record in gemini
}

adjudicated_by_id = {
    record["review_id"]: record
    for record in adjudicated
}

# Validate uniqueness and source coverage.
if len(human_by_id) != len(human):
    raise ValueError("Duplicate review IDs in human dataset.")

if len(gemini_by_id) != len(gemini):
    raise ValueError("Duplicate review IDs in Gemini dataset.")

if len(adjudicated_by_id) != len(adjudicated):
    raise ValueError("Duplicate review IDs in adjudicated dataset.")

human_ids = set(human_by_id)
gemini_ids = set(gemini_by_id)
adjudicated_ids = set(adjudicated_by_id)

if human_ids != gemini_ids:
    raise ValueError(
        f"Human/Gemini ID mismatch. "
        f"Human-only: {human_ids - gemini_ids}; "
        f"Gemini-only: {gemini_ids - human_ids}"
    )

if len(human_ids) != 120:
    raise ValueError(f"Expected 120 calibration records, found {len(human_ids)}.")

# Identify original agreements and disagreements.
disagreement_ids = {
    rid for rid in human_ids
    if human_by_id[rid]["human_grade"] != gemini_by_id[rid]["llm_grade"]
}

agreement_ids = human_ids - disagreement_ids

if len(agreement_ids) != 85:
    raise ValueError(
        f"Expected 85 agreements, found {len(agreement_ids)}."
    )

if len(disagreement_ids) != 35:
    raise ValueError(
        f"Expected 35 disagreements, found {len(disagreement_ids)}."
    )

if disagreement_ids != adjudicated_ids:
    raise ValueError(
        "Adjudicated IDs do not exactly match the original disagreement IDs. "
        f"Missing adjudications: {disagreement_ids - adjudicated_ids}; "
        f"Unexpected adjudications: {adjudicated_ids - disagreement_ids}"
    )

records = []

for rid in sorted(human_ids):
    h = human_by_id[rid]
    g = gemini_by_id[rid]
    review = review_by_id.get(rid, {})

    if h["question_id"] != g["question_id"]:
        raise ValueError(f"Question ID mismatch for {rid}.")

    if h["document"] != g["document"]:
        raise ValueError(f"Document mismatch for {rid}.")

    if h["section"] != g["section"]:
        raise ValueError(f"Section mismatch for {rid}.")

    if h["chunk_id"] != g["chunk_id"]:
        raise ValueError(f"Chunk ID mismatch for {rid}.")

    base = {
        "review_id": rid,
        "question_id": h["question_id"],
        "question": review.get("question"),
        "document": h["document"],
        "section": h["section"],
        "chunk_id": h["chunk_id"],
        "text": review.get("text"),
        "human_grade": h["human_grade"],
        "human_reason": h["human_reason"],
        "gemini_grade": g["llm_grade"],
        "gemini_reason": g["llm_reason"],
    }

    if rid in agreement_ids:
        base.update({
            "independent_grade": None,
            "independent_reason": None,
            "final_grade": h["human_grade"],
            "final_reason": (
                "Human and Gemini assigned the same grade. "
                "The shared grade was retained as the reference label."
            ),
            "adjudication_status": "consensus",
        })

    else:
        a = adjudicated_by_id[rid]

        # Cross-check adjudicated source grades against originals.
        if a["human_grade"] != h["human_grade"]:
            raise ValueError(f"Human grade mismatch in adjudication: {rid}")

        if a["gemini_grade"] != g["llm_grade"]:
            raise ValueError(f"Gemini grade mismatch in adjudication: {rid}")

        base.update({
            "independent_grade": a["independent_grade"],
            "independent_reason": a["independent_reason"],
            "final_grade": a["final_grade"],
            "final_reason": a["final_reason"],
            "adjudication_status": a["adjudication_status"],
        })

    if base["final_grade"] not in (0, 1, 2):
        raise ValueError(f"Invalid final grade for {rid}.")

    records.append(base)

metadata = {
    "dataset": "judge_calibration_reference_v1",
    "version": "1.0",
    "record_count": len(records),
    "original_judge_model": "gemini-3.5-flash-lite",
    "grade_scale": {
        "0": "Not relevant",
        "1": "Partially relevant / supporting context",
        "2": "Directly relevant",
    },
    "reference_construction": {
        "agreement_records": len(agreement_ids),
        "adjudicated_disagreement_records": len(disagreement_ids),
        "agreement_rule": "Retain shared human and Gemini grade.",
        "disagreement_rule": "Use final_grade from the adjudicated dataset.",
    },
    "adjudication_status_counts": dict(
        Counter(r["adjudication_status"] for r in records)
    ),
    "limitations": [
        "Reference labels are AI-assisted and are not SME-verified ground truth.",
        "The 35 disagreement records were independently assessed using question and retrieved chunk text, not complete source policy documents.",
        "The 120-record calibration sample was stratified by original Gemini grades and is not representative of the full retrieval candidate population.",
        "Agreement records retain their shared original grade and were not independently re-adjudicated.",
    ],
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

output = {
    "metadata": metadata,
    "records": records,
}

with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print("=" * 60)
print("CALIBRATION REFERENCE DATASET CREATED")
print("=" * 60)
print("Output:", OUTPUT_PATH)
print("Total records:", len(records))
print("Agreements:", len(agreement_ids))
print("Adjudicated disagreements:", len(disagreement_ids))
print("Status counts:", metadata["adjudication_status_counts"])
print("Question text available:", sum(bool(r["question"]) for r in records))
print("Chunk text available:", sum(bool(r["text"]) for r in records))
print("Final grade distribution:", dict(
    Counter(r["final_grade"] for r in records)
))
