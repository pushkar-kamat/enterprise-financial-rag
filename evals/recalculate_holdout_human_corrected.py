import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GRADING_PATH = ROOT / "evals/results/retrieval_holdout_grading_report_v1.json"
ABLATION_PATH = ROOT / "evals/results/retrieval_holdout_boilerplate_ablation_v2.json"
OUTPUT_PATH = (
    ROOT
    / "evals/results/retrieval_holdout_boilerplate_ablation_v2_human_corrected.json"
)

K = 5

# Exact identity: question_id + document + section + chunk_id
OVERRIDES = [
    {
        "question_id": "HO-004",
        "document": "01_Credit_Risk_Policy_CRP-001_v2.0.docx",
        "section": "9. DTI, FOIR and Existing Obligations",
        "chunk_id": 28,
        "old_grade": 0,
        "new_grade": 0,
        "reason": "DTI/FOIR content does not answer the bureau-score treatment question.",
    },
    {
        "question_id": "HO-004",
        "document": "04_Loan_Origination_Policy_LOP-002_v2.3.docx",
        "section": "14. Manual Underwriting",
        "chunk_id": 43,
        "old_grade": 1,
        "new_grade": 1,
        "reason": "Relevant supporting underwriting guidance, but does not establish the exact score threshold or treatment.",
    },
    {
        "question_id": "HO-021",
        "document": "04_Loan_Origination_Policy_LOP-002_v2.3.docx",
        "section": "14. Manual Underwriting",
        "chunk_id": 43,
        "old_grade": 1,
        "new_grade": 1,
        "reason": "Relevant guidance for cases outside straight-through criteria and material discrepancies.",
    },
    {
        "question_id": "HO-021",
        "document": "01_Credit_Risk_Policy_CRP-001_v2.0.docx",
        "section": "7. Credit Bureau and Credit Score Requirements",
        "chunk_id": 23,
        "old_grade": 0,
        "new_grade": 0,
        "reason": "Bureau-specific controls do not answer the broader question about missing critical data or out-of-ruleset approvals.",
    },
    {
        "question_id": "HO-024",
        "document": "04_Loan_Origination_Policy_LOP-002_v2.3.docx",
        "section": "17. Amended Applications and Exceptions",
        "chunk_id": 52,
        "old_grade": 2,
        "new_grade": 1,
        "reason": "Relevant to reassessment after material changes, but does not specify all evidence and controls to preserve.",
    },
    {
        "question_id": "HO-024",
        "document": "01_Credit_Risk_Policy_CRP-001_v2.0.docx",
        "section": "14. Credit Exceptions, Overrides and Manual Underwriting > Records and control evidence",
        "chunk_id": 45,
        "old_grade": 0,
        "new_grade": 1,
        "reason": "The listed records and evidence are relevant, but the chunk does not fully explain the correction-control process.",
    },
]


def identity(item):
    return (
        item["document"],
        item["section"],
        item["chunk_id"],
    )


def dcg(grades, k):
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades[:k], start=1)
    )


def calculate_metrics(top5, all_grades):
    ranked_grades = [item["relevance_grade"] for item in top5[:K]]

    relevant_retrieved = sum(g >= 1 for g in ranked_grades)
    total_relevant = sum(g >= 1 for g in all_grades)

    precision = relevant_retrieved / K
    recall = relevant_retrieved / total_relevant if total_relevant else 0.0

    reciprocal_rank = next(
        (1.0 / rank for rank, grade in enumerate(ranked_grades, 1) if grade >= 1),
        0.0,
    )

    ideal_grades = sorted(all_grades, reverse=True)
    ideal_dcg = dcg(ideal_grades, K)
    actual_dcg = dcg(ranked_grades, K)
    ndcg = actual_dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "precision_at_5": precision,
        "recall_at_5": recall,
        "mrr_at_5": reciprocal_rank,
        "ndcg_at_5": ndcg,
    }


def rounded_metrics(metrics):
    return {key: round(value, 6) for key, value in metrics.items()}


def main():
    grading = json.loads(GRADING_PATH.read_text())
    ablation = json.loads(ABLATION_PATH.read_text())

    grading_questions = {q["id"]: q for q in grading["questions"]}

    # Copy labels into a separate in-memory structure.
    corrected_grades = {}

    for qid, question in grading_questions.items():
        corrected_grades[qid] = {
            identity(chunk): chunk["relevance_grade"] for chunk in question["chunks"]
        }

    # Validate and apply each override exactly once.
    for override in OVERRIDES:
        qid = override["question_id"]
        key = identity(override)

        if qid not in corrected_grades:
            raise ValueError(f"Unknown question: {qid}")

        if key not in corrected_grades[qid]:
            raise ValueError(f"Override target not found: {qid}, {key}")

        actual_old_grade = corrected_grades[qid][key]

        if actual_old_grade != override["old_grade"]:
            raise ValueError(
                f"Old-grade mismatch for {qid}, {key}: "
                f"expected {override['old_grade']}, found {actual_old_grade}"
            )

        corrected_grades[qid][key] = override["new_grade"]

    results = {}

    for version in ["original_text", "cleaned_text"]:
        per_question = []

        for result in ablation[version]["per_question"]:
            qid = result["question_id"]
            source_question = grading_questions[qid]

            all_original_grades = [
                chunk["relevance_grade"] for chunk in source_question["chunks"]
            ]

            all_corrected_grades = [
                corrected_grades[qid][identity(chunk)]
                for chunk in source_question["chunks"]
            ]

            # Rebuild top-5 grades from the canonical grading report,
            # then apply corrected labels.
            top5 = []

            for item in result["top5"]:
                key = identity(item)

                if key not in corrected_grades[qid]:
                    raise ValueError(
                        f"Top-5 candidate missing from grading report: {qid}, {key}"
                    )

                top5.append(
                    {
                        **item,
                        "original_relevance_grade": item["relevance_grade"],
                        "relevance_grade": corrected_grades[qid][key],
                    }
                )

            original_metrics = calculate_metrics(result["top5"], all_original_grades)
            corrected_metrics = calculate_metrics(top5, all_corrected_grades)

            per_question.append(
                {
                    "question_id": qid,
                    "question": result["question"],
                    "original_judge_metrics": rounded_metrics(original_metrics),
                    "human_corrected_metrics": rounded_metrics(corrected_metrics),
                    "corrected_top5": top5,
                    "relevant_candidate_count_original": sum(
                        g >= 1 for g in all_original_grades
                    ),
                    "relevant_candidate_count_corrected": sum(
                        g >= 1 for g in all_corrected_grades
                    ),
                }
            )

        metric_names = [
            "precision_at_5",
            "recall_at_5",
            "mrr_at_5",
            "ndcg_at_5",
        ]

        original_summary = {
            metric: sum(row["original_judge_metrics"][metric] for row in per_question)
            / len(per_question)
            for metric in metric_names
        }

        corrected_summary = {
            metric: sum(row["human_corrected_metrics"][metric] for row in per_question)
            / len(per_question)
            for metric in metric_names
        }

        results[version] = {
            "original_judge_summary": rounded_metrics(original_summary),
            "human_corrected_summary": rounded_metrics(corrected_summary),
            "per_question": per_question,
        }

    original_by_id = {
        row["question_id"]: row for row in results["original_text"]["per_question"]
    }
    cleaned_by_id = {
        row["question_id"]: row for row in results["cleaned_text"]["per_question"]
    }

    corrected_deltas = []

    for qid in sorted(original_by_id):
        original_ndcg = original_by_id[qid]["human_corrected_metrics"]["ndcg_at_5"]
        cleaned_ndcg = cleaned_by_id[qid]["human_corrected_metrics"]["ndcg_at_5"]

        corrected_deltas.append(
            {
                "question_id": qid,
                "original_ndcg_at_5": original_ndcg,
                "cleaned_ndcg_at_5": cleaned_ndcg,
                "delta": round(cleaned_ndcg - original_ndcg, 6),
            }
        )

    summary_delta = {
        metric: round(
            results["cleaned_text"]["human_corrected_summary"][metric]
            - results["original_text"]["human_corrected_summary"][metric],
            6,
        )
        for metric in [
            "precision_at_5",
            "recall_at_5",
            "mrr_at_5",
            "ndcg_at_5",
        ]
    }

    output = {
        "metadata": {
            "experiment": "holdout_boilerplate_ablation_v2_human_corrected",
            "source_grading_report": str(GRADING_PATH.relative_to(ROOT)),
            "source_ablation_report": str(ABLATION_PATH.relative_to(ROOT)),
            "question_count": len(grading_questions),
            "evaluation_k": K,
            "relevance_threshold": "grade >= 1",
            "ndcg_gain": "2^grade - 1",
            "aggregation": "macro average across questions",
            "overrides_applied": len(OVERRIDES),
            "note": (
                "Proposed human adjudications. Original Gemini grades and "
                "source reports remain unchanged."
            ),
        },
        "overrides": OVERRIDES,
        "results": results,
        "corrected_cleaned_minus_original_summary_delta": summary_delta,
        "corrected_per_question_ndcg_deltas": corrected_deltas,
    }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False))

    print("\n" + "=" * 72)
    print("HUMAN-CORRECTED HOLDOUT ABLATION RESULTS")
    print("=" * 72)

    for version, result in results.items():
        print(f"\n{version}")
        print("Original judge:", result["original_judge_summary"])
        print("Human corrected:", result["human_corrected_summary"])

    print("\nCorrected cleaned-minus-original summary delta:")
    print(json.dumps(summary_delta, indent=2))

    print("\nCorrected per-question nDCG deltas:")
    for row in corrected_deltas:
        print(
            f"{row['question_id']}: "
            f"{row['original_ndcg_at_5']:.6f} -> "
            f"{row['cleaned_ndcg_at_5']:.6f} "
            f"({row['delta']:+.6f})"
        )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
