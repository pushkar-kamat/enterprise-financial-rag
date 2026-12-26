
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = (
    ROOT / "evals/results/calibration/judge_calibration_reference_v1.json"
)
OUTPUT_PATH = (
    ROOT / "evals/results/calibration/judge_calibration_metrics_v1.json"
)

LABELS = [0, 1, 2]


def calculate_metrics(records, subset_name):
    y_true = [r["final_grade"] for r in records]
    y_pred = [r["gemini_grade"] for r in records]

    n = len(records)
    if not n:
        raise ValueError(f"No records in subset: {subset_name}")

    matrix = [[0 for _ in LABELS] for _ in LABELS]

    for actual, predicted in zip(y_true, y_pred):
        matrix[actual][predicted] += 1

    accuracy = sum(
        actual == predicted
        for actual, predicted in zip(y_true, y_pred)
    ) / n

    per_class = {}

    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[row][label] for row in LABELS) - tp
        fn = sum(matrix[label][col] for col in LABELS) - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        per_class[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(matrix[label]),
        }

    macro_f1 = sum(
        per_class[str(label)]["f1"] for label in LABELS
    ) / len(LABELS)

    total_support = sum(
        per_class[str(label)]["support"] for label in LABELS
    )

    weighted_f1 = sum(
        per_class[str(label)]["f1"]
        * per_class[str(label)]["support"]
        for label in LABELS
    ) / total_support

    # Linear and quadratic weighted Cohen's kappa.
    actual_counts = Counter(y_true)
    predicted_counts = Counter(y_pred)

    observed_disagreement = 0
    expected_disagreement = 0

    observed_linear = 0
    expected_linear = 0

    for i in LABELS:
        for j in LABELS:
            weight_linear = abs(i - j) / 2
            weight_quadratic = ((i - j) / 2) ** 2

            observed_linear += weight_linear * matrix[i][j] / n
            observed_disagreement += (
                weight_quadratic * matrix[i][j] / n
            )

            expected_probability = (
                actual_counts[i] * predicted_counts[j] / (n * n)
            )

            expected_linear += weight_linear * expected_probability
            expected_disagreement += (
                weight_quadratic * expected_probability
            )

    linear_kappa = (
        1 - observed_linear / expected_linear
        if expected_linear else None
    )

    quadratic_kappa = (
        1 - observed_disagreement / expected_disagreement
        if expected_disagreement else None
    )

    return {
        "subset": subset_name,
        "sample_size": n,
        "exact_agreement": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "linear_weighted_kappa": linear_kappa,
        "quadratic_weighted_kappa": quadratic_kappa,
        "confusion_matrix": {
            "rows_actual_columns_predicted": matrix,
            "label_order": LABELS,
        },
        "per_class_metrics": per_class,
        "actual_grade_distribution": dict(
            sorted(Counter(y_true).items())
        ),
        "predicted_grade_distribution": dict(
            sorted(Counter(y_pred).items())
        ),
    }


with REFERENCE_PATH.open(encoding="utf-8") as f:
    dataset = json.load(f)

records = dataset["records"]

all_records = records
disagreement_records = [
    r for r in records
    if r["adjudication_status"] != "consensus"
]

results = {
    "metadata": {
        "dataset": "judge_calibration_metrics_v1",
        "reference_dataset": str(REFERENCE_PATH),
        "judge_model": "gemini-3.5-flash-lite",
        "important_caveat": (
            "The full-sample metrics are optimistic because the 85 "
            "consensus reference labels were constructed from matching "
            "human and Gemini grades. The disagreement-only subset is "
            "conditional on disagreement and is not population "
            "representative. Reference labels are not SME-verified."
        ),
    },
    "all_120_records": calculate_metrics(
        all_records, "All 120 calibration records"
    ),
    "35_disagreement_records": calculate_metrics(
        disagreement_records, "35 original disagreement records"
    ),
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

for key in ["all_120_records", "35_disagreement_records"]:
    result = results[key]

    print("\n" + "=" * 60)
    print(result["subset"])
    print("=" * 60)
    print("Sample size:", result["sample_size"])
    print(f"Exact agreement: {result['exact_agreement']:.4f}")
    print(f"Macro F1: {result['macro_f1']:.4f}")
    print(f"Weighted F1: {result['weighted_f1']:.4f}")
    print(f"Linear weighted kappa: {result['linear_weighted_kappa']}")
    print(f"Quadratic weighted kappa: {result['quadratic_weighted_kappa']}")
    print("Confusion matrix:")
    for row in result["confusion_matrix"]["rows_actual_columns_predicted"]:
        print(row)
    print("Per-class metrics:")
    for label, metrics in result["per_class_metrics"].items():
        print(f"Grade {label}: {metrics}")

print("\nMetrics saved to:", OUTPUT_PATH)
