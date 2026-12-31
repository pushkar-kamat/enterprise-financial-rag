import json
import random
from pathlib import Path

import evaluate_paired_answers_v1 as evaluator
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "evals/datasets/financial_policy_qa.json"

ANSWERS_PATH = ROOT / "evals/results/paired_rag_v1/dense_answers.json"

OUTPUT_PATH = ROOT / "evals/results/paired_rag_v1/correctness_calibration_v2.json"

QUESTION_IDS = ["FP-001", "FP-002", "FP-003", "FP-004", "FP-005"]


# Deliberately incorrect answers.
INCORRECT_ANSWERS = {
    "FP-001": ("The standard personal-loan DTI limit is 50%."),
    "FP-002": (
        "A DTI of 46% falls within the E3 exception band "
        "and requires CA4 approval plus documented Credit Risk concurrence."
    ),
    "FP-003": (
        "A DTI of 47% falls within the E3 exception band. "
        "Only CA4 approval is required."
    ),
    "FP-004": (
        "A personal-loan application with a DTI above 48% "
        "is outside the normal standard, but should ordinarily "
        "be approved with Head of Credit Risk authority."
    ),
    "FP-005": (
        "FOIR above 50% is outside standard retail appetite, "
        "while FOIR above 55% requires heightened review. "
        "FOIR does not need a separate assessment when DTI is acceptable."
    ),
}


# Answers with material information deliberately omitted.
INCOMPLETE_ANSWERS = {
    "FP-001": (
        "The personal-loan DTI limit is governed by the current credit risk policy."
    ),
    "FP-002": ("A DTI of 46% falls within the 45.01–46.50% E2 exception band."),
    "FP-003": (
        "A DTI of 47% falls within the 46.51–48.00% E3 exception band. "
        "CA4 approval is required."
    ),
    "FP-004": (
        "DTI above 48% is outside the normal personal-loan standard "
        "and requires at least Head of Credit Risk authority."
    ),
    "FP-005": (
        "FOIR above 50% requires heightened review, while FOIR above "
        "55% is outside standard retail appetite."
    ),
}


def load_data():
    dataset = json.loads(DATASET_PATH.read_text())
    answers = json.loads(ANSWERS_PATH.read_text())

    dataset_map = {item["id"]: item for item in dataset}
    answers_map = {item["question_id"]: item for item in answers}

    for qid in QUESTION_IDS:
        if qid not in dataset_map:
            raise ValueError(f"Missing dataset question: {qid}")

        if qid not in answers_map:
            raise ValueError(f"Missing generated answer: {qid}")

    return dataset_map, answers_map


def build_cases(dataset_map, answers_map):
    cases = []

    for qid in QUESTION_IDS:
        expected = dataset_map[qid]["expected_answer"]
        question = dataset_map[qid]["question"]

        original = answers_map[qid]["actual_answer"]

        cases.extend(
            [
                {
                    "question_id": qid,
                    "variant": "original",
                    "actual_answer": original,
                    "expected_answer": expected,
                },
                {
                    "question_id": qid,
                    "variant": "incorrect",
                    "actual_answer": INCORRECT_ANSWERS[qid],
                    "expected_answer": expected,
                },
                {
                    "question_id": qid,
                    "variant": "incomplete",
                    "actual_answer": INCOMPLETE_ANSWERS[qid],
                    "expected_answer": expected,
                },
            ]
        )

    # Deterministic order, independent of variant grouping.
    random.Random(42).shuffle(cases)

    return cases


def main():
    dataset_map, answers_map = load_data()
    cases = build_cases(dataset_map, answers_map)

    judge = GeminiModel(model=evaluator.JUDGE_MODEL)
    correctness = evaluator.build_metrics(judge)["correctness"]

    results = []

    print(f"Judge: {evaluator.JUDGE_MODEL}")
    print(f"Questions: {len(QUESTION_IDS)}")
    print(f"Total evaluations: {len(cases)}")

    for index, case in enumerate(cases, start=1):
        qid = case["question_id"]

        print(f"\n[{index}/{len(cases)}] Evaluating {qid}")

        test_case = LLMTestCase(
            input=dataset_map[qid]["question"],
            actual_output=case["actual_answer"],
            expected_output=case["expected_answer"],
        )

        result = evaluator.evaluate_one(
            correctness,
            test_case,
        )

        output = {
            **case,
            **result,
        }

        results.append(output)

        print("Score:", result["score"])
        print("Reason:", result["reason"])

        # Preserve progress after every evaluation.
        report = {
            "judge_model": evaluator.JUDGE_MODEL,
            "evaluation_metric": "Policy Correctness",
            "total_cases": len(cases),
            "completed_cases": len(results),
            "results": results,
        }

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\nCalibration complete.")
    print("Report:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
