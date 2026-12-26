
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HUMAN_PATH = ROOT / "evals/results/judge_calibration_human_v1.json"
LLM_PATH = ROOT / "evals/results/judge_calibration_key_v1.json"

OUTPUT_DIR = ROOT / "evals/results"
REPORT_PATH = OUTPUT_DIR / "judge_calibration_analysis_v1.json"
DISAGREEMENTS_PATH = OUTPUT_DIR / "judge_calibration_disagreements_v1.csv"

LABELS = [0, 1, 2]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_grade(value, field, review_id):
    if isinstance(value, bool) or value not in LABELS:
        raise ValueError(
            f"Invalid {field} for {review_id}: {value!r}. Expected 0, 1, or 2."
        )
    return int(value)


def load_and_join():
    human_data = load_json(HUMAN_PATH)
    llm_data = load_json(LLM_PATH)

    if not isinstance(human_data, dict):
        raise TypeError("Human review file must be a dictionary keyed by review_id.")

    if not isinstance(llm_data, list):
        raise TypeError("LLM answer key must be a list.")

    human_by_id = {}
    for key, record in human_data.items():
        if not isinstance(record, dict):
            raise TypeError(f"Human record {key} is not a dictionary.")

        review_id = record.get("review_id", key)
        if review_id in human_by_id:
            raise ValueError(f"Duplicate human review_id: {review_id}")

        human_by_id[review_id] = record

    llm_by_id = {}
    for record in llm_data:
        review_id = record["review_id"]
        if review_id in llm_by_id:
            raise ValueError(f"Duplicate LLM review_id: {review_id}")
        llm_by_id[review_id] = record

    human_ids = set(human_by_id)
    llm_ids = set(llm_by_id)

    if human_ids != llm_ids:
        print("Human-only IDs:", sorted(human_ids - llm_ids))
        print("LLM-only IDs:", sorted(llm_ids - human_ids))
        raise ValueError("Human and LLM review IDs do not match exactly.")

    rows = []

    for review_id in sorted(human_ids):
        human = human_by_id[review_id]
        llm = llm_by_id[review_id]

        human_grade = validate_grade(
            human.get("human_grade"), "human_grade", review_id
        )
        llm_grade = validate_grade(
            llm.get("llm_grade"), "llm_grade", review_id
        )

        rows.append({
            "review_id": review_id,
            "question_id": human.get("question_id", llm.get("question_id")),
            "document": human.get("document", llm.get("document")),
            "section": human.get("section", llm.get("section")),
            "chunk_id": human.get("chunk_id", llm.get("chunk_id")),
            "human_grade": human_grade,
            "human_reason": human.get("human_reason", ""),
            "llm_grade": llm_grade,
            "llm_reason": llm.get("llm_reason", ""),
        })

    return rows


def confusion_matrix(rows):
    matrix = {h: {l: 0 for l in LABELS} for h in LABELS}

    for row in rows:
        matrix[row["human_grade"]][row["llm_grade"]] += 1

    return matrix


def cohen_kappa(matrix, weight_type=None):
    n = sum(sum(matrix[h].values()) for h in LABELS)

    if n == 0:
        return None

    human_counts = {
        h: sum(matrix[h].values())
        for h in LABELS
    }
    llm_counts = {
        l: sum(matrix[h][l] for h in LABELS)
        for l in LABELS
    }

    observed = 0.0
    expected = 0.0

    for h in LABELS:
        for l in LABELS:
            if weight_type == "linear":
                weight = abs(h - l) / 2
            elif weight_type == "quadratic":
                weight = ((h - l) / 2) ** 2
            else:
                weight = 0 if h == l else 1

            observed += weight * matrix[h][l] / n
            expected += weight * human_counts[h] * llm_counts[l] / (n * n)

    if expected == 0:
        return None

    return 1 - observed / expected


def classification_metrics(matrix):
    result = {}
    total = sum(sum(matrix[h].values()) for h in LABELS)

    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[h][label] for h in LABELS if h != label)
        fn = sum(matrix[label][l] for l in LABELS if l != label)
        support = sum(matrix[label].values())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        result[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    macro = {
        metric: sum(result[str(label)][metric] for label in LABELS) / len(LABELS)
        for metric in ["precision", "recall", "f1"]
    }

    weighted = {
        metric: sum(
            result[str(label)][metric] * result[str(label)]["support"]
            for label in LABELS
        ) / total if total else 0.0
        for metric in ["precision", "recall", "f1"]
    }

    return {
        "per_class": result,
        "macro_average": macro,
        "weighted_average": weighted,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_and_join()

    if len(rows) != 120:
        raise ValueError(f"Expected 120 matched records, got {len(rows)}.")

    matrix = confusion_matrix(rows)
    exact_agreement = sum(
        row["human_grade"] == row["llm_grade"] for row in rows
    )
    disagreement_rows = [
        row for row in rows
        if row["human_grade"] != row["llm_grade"]
    ]

    human_distribution = Counter(row["human_grade"] for row in rows)
    llm_distribution = Counter(row["llm_grade"] for row in rows)

    report = {
        "metadata": {
            "sample_size": len(rows),
            "human_source": str(HUMAN_PATH.relative_to(ROOT)),
            "llm_source": str(LLM_PATH.relative_to(ROOT)),
            "labels": LABELS,
            "sampling_note": (
                "Stratified sample of 40 records per original LLM grade. "
                "Metrics describe this balanced calibration sample and "
                "should not be interpreted as population-level estimates."
            ),
        },
        "human_grade_distribution": {
            str(k): human_distribution.get(k, 0) for k in LABELS
        },
        "llm_grade_distribution": {
            str(k): llm_distribution.get(k, 0) for k in LABELS
        },
        "confusion_matrix": {
            str(h): {str(l): matrix[h][l] for l in LABELS}
            for h in LABELS
        },
        "exact_agreement": {
            "agreements": exact_agreement,
            "disagreements": len(disagreement_rows),
            "rate": exact_agreement / len(rows),
        },
        "cohen_kappa": cohen_kappa(matrix),
        "linear_weighted_kappa": cohen_kappa(matrix, "linear"),
        "quadratic_weighted_kappa": cohen_kappa(matrix, "quadratic"),
        "classification_metrics": classification_metrics(matrix),
        "disagreement_analysis": {
            "total": len(disagreement_rows),
            "human_lower_than_llm": sum(
                r["human_grade"] < r["llm_grade"]
                for r in disagreement_rows
            ),
            "human_higher_than_llm": sum(
                r["human_grade"] > r["llm_grade"]
                for r in disagreement_rows
            ),
        },
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with DISAGREEMENTS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "review_id", "question_id", "document", "section", "chunk_id",
                "human_grade", "human_reason", "llm_grade", "llm_reason",
            ],
        )
        writer.writeheader()
        writer.writerows(disagreement_rows)

    print("\n" + "=" * 65)
    print("JUDGE CALIBRATION ANALYSIS")
    print("=" * 65)
    print(f"Matched records: {len(rows)}")
    print(f"Exact agreement: {exact_agreement}/{len(rows)} "
          f"({exact_agreement / len(rows):.1%})")
    print(f"Disagreements: {len(disagreement_rows)}")

    print("\nConfusion matrix (rows = human, columns = Gemini)")
    print("          Gemini 0  Gemini 1  Gemini 2")
    for h in LABELS:
        print(
            f"Human {h}      "
            f"{matrix[h][0]:>5}     "
            f"{matrix[h][1]:>5}     "
            f"{matrix[h][2]:>5}"
        )

    print("\nCohen's kappa:", report["cohen_kappa"])
    print("Linear weighted kappa:", report["linear_weighted_kappa"])
    print("Quadratic weighted kappa:", report["quadratic_weighted_kappa"])

    print("\nDisagreement direction:")
    print("Human grade lower than Gemini:",
          report["disagreement_analysis"]["human_lower_than_llm"])
    print("Human grade higher than Gemini:",
          report["disagreement_analysis"]["human_higher_than_llm"])

    print("\nPer-class metrics:")
    for label, metrics in report["classification_metrics"]["per_class"].items():
        print(
            f"Grade {label}: "
            f"Precision={metrics['precision']:.3f}, "
            f"Recall={metrics['recall']:.3f}, "
            f"F1={metrics['f1']:.3f}, "
            f"Support={metrics['support']}"
        )

    print("\nSaved:")
    print(REPORT_PATH)
    print(DISAGREEMENTS_PATH)


if __name__ == "__main__":
    main()
