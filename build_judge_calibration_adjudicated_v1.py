#!/usr/bin/env python3
"""
Build the adjudicated 35-record calibration dataset.

Expected inputs (defaults):
  evals/results/judge_calibration_disagreements_detailed_v1.json
  evals/results/judge_calibration_human_v1.json
  evals/results/judge_calibration_key_v1.json

Output:
  evals/results/calibration/judge_calibration_adjudicated_v1.json

The independent assessments below were made from each question and retrieved
chunk text, not from a complete SME review of the source policy documents.
They are a second-pass model assessment, not authoritative gold labels.
"""

import json
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
DETAIL_PATH = ROOT / "evals/results/judge_calibration_disagreements_detailed_v1.json"
HUMAN_PATH = ROOT / "evals/results/judge_calibration_human_v1.json"
GEMINI_PATH = ROOT / "evals/results/judge_calibration_key_v1.json"
OUTPUT_PATH = ROOT / "evals/results/calibration/judge_calibration_adjudicated_v1.json"

# review_id: (independent_grade, independent_reason)
ADJUDICATIONS = {
    "CAL-001": (2, "The chunk directly enumerates the exception-request evidence needed for assessment: the request, rule reference, applicant facts, approver decision, and timestamp."),
    "CAL-004": (1, "The chunk gives transitional DTI thresholds, but does not establish the applicable approval band and authority for a 47.2% application without the relevant date and routing detail."),
    "CAL-007": (2, "The statement that committee approval does not remove operational pre-disbursement checks directly supports the distinction between credit approval and operational readiness."),
    "CAL-008": (1, "The chunk supports separation between operations maker-checker permissions and credit-decision rights, but does not directly establish the separate authority test for an exception approver versus the loan's monetary authority."),
    "CAL-011": (0, "The chunk gives general CA1/CA2 personal-loan monetary limits but contains no score-630 rule, score band, or related minimum approval authority."),
    "CAL-012": (0, "The chunk concerns the information to include in an exception request, not the DTI classification or approval route for a 47.2% personal-loan application."),
    "CAL-016": (2, "The chunk explicitly requires Approved and Disbursed to remain separate statuses, directly supporting the distinction asked about."),
    "CAL-017": (1, "The chunk addresses conditions that must be met before final approval or disbursement and expiry/revalidation controls, but does not by itself provide the complete standard approval-validity rule asked about."),
    "CAL-019": (2, "The chunk directly states that a duplicate application may be closed after confirming which record remains active."),
    "CAL-020": (1, "The chunk gives relevant exception-governance principles, including approval timing and non-waivable rules, but does not directly define Operations' authority over a material post-approval credit condition."),
    "CAL-021": (1, "The chunk supports obtaining a fresh bureau check when approval validity expires before disbursement, but does not provide the standard validity period requested in the question."),
    "CAL-022": (1, "The chunk rules out sales importance or relationship value as sufficient compensating factors, but does not set out the positive evidence-based factors the question also asks about."),
    "CAL-044": (2, "The chunk describes the documented manual fallback when automated decisioning is unavailable or invalid, directly addressing out-of-ruleset or invalid automated outcomes."),
    "CAL-048": (2, "The chunk explicitly requires concurrent Northstar applications to be reviewed for leverage or fraud concerns, directly relevant to multiple active applications."),
    "CAL-050": (1, "The chunk establishes the 45% standard DTI and current exception framework, but does not itself give the precise DTI band and approval authority for 47.2%."),
    "CAL-055": (0, "The chunk describes general amended-application and re-underwriting triggers but gives no bureau-score threshold or specific treatment for a score of 645."),
    "CAL-058": (0, "This is a contents-only chunk. It points to relevant sections but contains no substantive rules for distinguishing application outcomes."),
    "CAL-061": (2, "The chunk directly describes the duplicate-application closure control after identifying the active record."),
    "CAL-062": (0, "The chunk provides monetary approval limits but no DTI thresholds, classification, or routing for a 47.2% DTI application."),
    "CAL-064": (0, "The chunk addresses fraud and duplicate-application controls, not the distinction between a bureau identity match and completion of formal identity verification."),
    "CAL-069": (2, "The chunk lists amendment controls including an amendment log, before/after values, revised underwriting, and a new exception or approval where applicable."),
    "CAL-071": (1, "The example concerns an undeclared loan identified through a bureau rather than bank-statement analysis. It is analogous supporting context, not a direct match to the stated discovery method."),
    "CAL-073": (1, "The general retail monetary limit is relevant, but the chunk does not establish the applicable new-vehicle product cap or any lower product-specific restriction."),
    "CAL-077": (2, "The chunk explicitly identifies a new obligation as a trigger for re-underwriting, directly relevant to an undeclared recurring loan discovered during assessment."),
    "CAL-083": (1, "The matrix gives CA1's general personal-loan monetary limit, but does not resolve the separate Risk Grade 4 restriction asked about."),
    "CAL-088": (2, "The chunk explicitly caps CA1 new-vehicle finance authority at ₹8 lakh, directly showing that a ₹9 lakh request exceeds that limit."),
    "CAL-089": (1, "The chunk identifies lower score bands as a possible E2 exception category, but does not establish the exact 645 threshold or the treatment of that score."),
    "CAL-094": (0, "The example concerns a different score/DTI combination and does not establish the CA1 authority or Risk Grade 4 restriction for the stated ₹9 lakh personal loan."),
    "CAL-096": (1, "The chunk says scores below enterprise or product thresholds require enhanced review or an exception route, but does not establish whether 645 is below the applicable threshold."),
    "CAL-098": (2, "The chunk addresses the insufficiency of collateral alone and identifies evidence-dependent factors such as bonus, sale proceeds, or refinancing, covering both sides of the question."),
    "CAL-107": (1, "The chunk supports checking delegated authority against product, amount, risk grade, and exception status, but does not state the specific limits needed to decide the complete scenario."),
    "CAL-108": (0, "This is a contents-only chunk. The section title indicates the topic but supplies no substantive compensating-factor rules."),
    "CAL-109": (1, "The chunk supports controlled reassessment when material application changes occur, including renewed affordability and authority checks, but does not specifically require or describe an amendment log/change-history record."),
    "CAL-116": (2, "The chunk directly states that DTI exceptions, low-score exceptions, and Risk Grade 4 cases may require higher authority than the amount alone."),
    "CAL-117": (0, "The chunk concerns affordability and fixed obligations, not which compensating factors can support an exception or which are insufficient on their own."),
}

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def main():
    detailed = load_json(DETAIL_PATH)
    human_source = load_json(HUMAN_PATH)
    gemini_source = load_json(GEMINI_PATH)

    if not isinstance(detailed, list):
        raise TypeError("Detailed disagreements file must be a JSON list.")
    if not isinstance(human_source, dict):
        raise TypeError("Human calibration file must be a dictionary keyed by review_id.")
    if not isinstance(gemini_source, list):
        raise TypeError("Gemini calibration key file must be a JSON list.")

    human_by_id = human_source
    gemini_by_id = {r["review_id"]: r for r in gemini_source}

    detail_ids = [r["review_id"] for r in detailed]
    if len(detail_ids) != 35 or len(set(detail_ids)) != 35:
        raise ValueError(f"Expected exactly 35 unique detailed disagreement records; got {len(detail_ids)}.")
    if set(detail_ids) != set(ADJUDICATIONS):
        missing = sorted(set(detail_ids) - set(ADJUDICATIONS))
        extra = sorted(set(ADJUDICATIONS) - set(detail_ids))
        raise ValueError(f"Adjudication mapping mismatch. Missing={missing}; extra={extra}")

    records = []
    for src in detailed:
        rid = src["review_id"]
        if rid not in human_by_id or rid not in gemini_by_id:
            raise ValueError(f"{rid}: missing from human or Gemini source.")

        h = human_by_id[rid]
        g = gemini_by_id[rid]

        # Cross-check identity/metadata and grades across all three source files.
        for field in ("question_id", "document", "section", "chunk_id"):
            if field in src and field in h and src[field] != h[field]:
                raise ValueError(f"{rid}: human source mismatch for {field}: {src[field]!r} != {h[field]!r}")
            if field in src and field in g and src[field] != g[field]:
                raise ValueError(f"{rid}: Gemini source mismatch for {field}: {src[field]!r} != {g[field]!r}")

        human_grade = src["human_grade"]
        gemini_grade = src["gemini_grade"]
        if human_grade != h["human_grade"]:
            raise ValueError(f"{rid}: human grade mismatch.")
        if gemini_grade != g["llm_grade"]:
            raise ValueError(f"{rid}: Gemini grade mismatch.")

        independent_grade, independent_reason = ADJUDICATIONS[rid]
        if any(x not in (0, 1, 2) for x in (human_grade, gemini_grade, independent_grade)):
            raise ValueError(f"{rid}: grade outside allowed set {{0,1,2}}.")

        if independent_grade == human_grade:
            status = "human_confirmed"
        elif independent_grade == gemini_grade:
            status = "gemini_confirmed"
        else:
            status = "revised"

        # Preserve the detailed record's source text/reasons; use the human
        # source's reason only if the detailed record does not contain it.
        human_reason = src.get("human_reason", h.get("human_reason", ""))
        gemini_reason = src.get("gemini_reason", g.get("llm_reason", ""))

        records.append({
            "review_id": rid,
            "question_id": src["question_id"],
            "question": src["question"],
            "document": src["document"],
            "section": src["section"],
            "chunk_id": src["chunk_id"],
            "text": src["text"],
            "human_grade": human_grade,
            "human_reason": human_reason,
            "gemini_grade": gemini_grade,
            "gemini_reason": gemini_reason,
            "independent_grade": independent_grade,
            "independent_reason": independent_reason,
            "final_grade": independent_grade,
            "final_reason": independent_reason,
            "adjudication_status": status,
            "adjudication_method": "Independent second-pass model assessment using the question and retrieved chunk text; not a full-document SME review."
        })

    # Stable ordering by review number.
    records.sort(key=lambda r: int(r["review_id"].split("-")[1]))
    counts = Counter(r["adjudication_status"] for r in records)

    output = {
        "metadata": {
            "dataset": "judge_calibration_adjudicated_v1",
            "record_count": len(records),
            "source_scope": "All 35 disagreements in the 120-record calibration sample; not the full 120-record sample.",
            "original_judge_model": "gemini-3.5-flash-lite",
            "grade_scale": {
                "0": "Not relevant",
                "1": "Partially relevant / supporting context",
                "2": "Directly relevant"
            },
            "adjudication_method": "Independent second-pass model assessment of each question and retrieved chunk text.",
            "limitations": [
                "The independent assessment did not inspect the complete source policy documents.",
                "The adjudicated labels are not SME-verified ground truth.",
                "Human-confirmed and Gemini-confirmed indicate agreement with the independent assessment, not proof of objective correctness.",
                "The 35 records are the disagreement subset and are not a representative sample of all retrieval candidates."
            ],
            "adjudication_status_counts": {
                "human_confirmed": counts.get("human_confirmed", 0),
                "gemini_confirmed": counts.get("gemini_confirmed", 0),
                "revised": counts.get("revised", 0)
            }
        },
        "records": records
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # Re-open and validate the written artifact.
    with OUTPUT_PATH.open("r", encoding="utf-8") as f:
        check = json.load(f)
    assert len(check["records"]) == 35
    assert len({r["review_id"] for r in check["records"]}) == 35
    assert all(r["final_grade"] in (0, 1, 2) for r in check["records"])
    assert Counter(r["adjudication_status"] for r in check["records"]) == counts

    print(f"Created: {OUTPUT_PATH}")
    print(f"Records: {len(records)}")
    print(f"Status counts: {dict(counts)}")
    print("Validation: passed")

if __name__ == "__main__":
    main()
