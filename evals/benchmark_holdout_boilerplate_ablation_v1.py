
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CANDIDATES_PATH = (
    ROOT / "evals/results/retrieval_holdout_candidates_v1.json"
)
GRADES_PATH = (
    ROOT / "evals/results/retrieval_holdout_grading_report_v1.json"
)
OUTPUT_PATH = (
    ROOT / "evals/results/retrieval_holdout_boilerplate_ablation_v1.json"
)

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
BATCH_SIZE = 16
MAX_LENGTH = 512
EVAL_K = 5

# Only exact, known generic boilerplate sentences.
# These are removed from reranker input, not from source documents.
BOILERPLATE = [
    "Credit Governance requires the request, rationale, authority and outcome to remain reconstructable from the controlled record. The requirements in this section apply unless a documented product rule, approved exception, or later effective instruction expressly provides otherwise.",

    "Credit Risk expects documented judgement, clear ownership and evidence that can be reconstructed after the decision. The requirements in this section apply unless a documented product rule, approved exception, or later effective instruction expressly provides otherwise.",

    "Authority administration treats the controlled schedule as the source of decision rights; workflow permissions are supporting evidence only. The requirements in this section apply unless a documented product rule, approved exception, or later effective instruction expressly provides otherwise.",

    "Origination teams are expected to preserve a clear stage-by-stage record and to return incomplete or changed cases to the correct control owner rather than work around the workflow. The requirements in this section apply unless a documented product rule, approved exception, or later effective instruction expressly provides otherwise.",

    "The requirements in this section apply unless a documented product rule, approved exception, or later effective instruction expressly provides otherwise.",
]


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(ranked_chunks, all_chunks, k=5):
    """
    Precision, recall and MRR use binary relevance:
    grade >= 1 is relevant.

    nDCG uses graded relevance:
    gain = 2^grade - 1.
    """

    top = ranked_chunks[:k]

    relevant_total = sum(
        1 for chunk in all_chunks
        if chunk["relevance_grade"] >= 1
    )

    relevant_top = sum(
        1 for chunk in top
        if chunk["relevance_grade"] >= 1
    )

    precision = relevant_top / k if k else 0.0

    recall = (
        relevant_top / relevant_total
        if relevant_total
        else 0.0
    )

    reciprocal_rank = 0.0

    for rank, chunk in enumerate(top, start=1):
        if chunk["relevance_grade"] >= 1:
            reciprocal_rank = 1.0 / rank
            break

    def dcg(chunks):
        score = 0.0

        for rank, chunk in enumerate(chunks[:k], start=1):
            grade = chunk["relevance_grade"]
            gain = (2 ** grade) - 1
            score += gain / np.log2(rank + 1)

        return score

    ideal = sorted(
        all_chunks,
        key=lambda x: x["relevance_grade"],
        reverse=True
    )

    ideal_dcg = dcg(ideal)
    actual_dcg = dcg(top)

    ndcg = (
        actual_dcg / ideal_dcg
        if ideal_dcg > 0
        else 0.0
    )

    return {
        "precision_at_5": round(float(precision), 6),
        "recall_at_5": round(float(recall), 6),
        "mrr_at_5": round(float(reciprocal_rank), 6),
        "ndcg_at_5": round(float(ndcg), 6),
    }


def summarize(per_question):
    metric_names = [
        "precision_at_5",
        "recall_at_5",
        "mrr_at_5",
        "ndcg_at_5",
    ]

    result = {}

    for metric in metric_names:
        values = [
            item["metrics"][metric]
            for item in per_question
        ]

        result[metric] = round(float(np.mean(values)), 6)

    return result


# ============================================================
# TEXT ABLATION
# ============================================================

def remove_boilerplate(text):
    cleaned = text

    for sentence in BOILERPLATE:
        cleaned = cleaned.replace(sentence, "")

    # Normalize excessive blank lines.
    lines = [line.rstrip() for line in cleaned.splitlines()]

    normalized = []
    previous_blank = False

    for line in lines:
        is_blank = not line.strip()

        if is_blank and previous_blank:
            continue

        normalized.append(line)
        previous_blank = is_blank

    return "\n".join(normalized).strip()


# ============================================================
# DATA LOADING
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_dataset():
    candidates_data = load_json(CANDIDATES_PATH)
    grades_data = load_json(GRADES_PATH)

    candidate_questions = candidates_data["questions"]
    grade_questions = grades_data["questions"]

    grade_lookup = {}

    for question in grade_questions:
        qid = question["id"]

        for chunk in question["chunks"]:
            key = (
                chunk["document"],
                chunk["section"],
                chunk["chunk_id"],
            )

            if key in grade_lookup:
                raise ValueError(
                    f"Duplicate grading key: {qid} {key}"
                )

            grade_lookup[(qid, *key)] = chunk["relevance_grade"]

    dataset = []

    for question in candidate_questions:
        qid = question["id"]
        query = question["question"]

        chunks = []

        for candidate in question["all_candidates"]:
            key = (
                qid,
                candidate["document"],
                candidate["section"],
                candidate["chunk_id"],
            )

            if key not in grade_lookup:
                raise ValueError(
                    f"Missing grade for {qid}: {key}"
                )

            original_text = candidate["text"]
            cleaned_text = remove_boilerplate(original_text)

            chunks.append({
                "document": candidate["document"],
                "section": candidate["section"],
                "chunk_id": candidate["chunk_id"],
                "dense_rank": candidate["dense_rank"],
                "dense_score": candidate.get("dense_score"),
                "relevance_grade": grade_lookup[key],
                "original_text": original_text,
                "cleaned_text": cleaned_text,
                "removed_chars": (
                    len(original_text) - len(cleaned_text)
                ),
            })

        if len(chunks) != 50:
            raise ValueError(
                f"{qid}: expected 50 candidates, got {len(chunks)}"
            )

        dataset.append({
            "question_id": qid,
            "question": query,
            "chunks": chunks,
        })

    if len(dataset) != 24:
        raise ValueError(
            f"Expected 24 questions, got {len(dataset)}"
        )

    return dataset


# ============================================================
# MODEL SCORING
# ============================================================

def score_variant(model, dataset, text_field):
    per_question = []
    total_pairs = 0
    total_latency = 0.0

    for question in dataset:
        qid = question["question_id"]
        query = question["question"]
        chunks = question["chunks"]

        pairs = [
            [query, chunk[text_field]]
            for chunk in chunks
        ]

        start = time.perf_counter()

        scores = model.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        elapsed = time.perf_counter() - start

        total_pairs += len(pairs)
        total_latency += elapsed

        ranked = []

        for chunk, score in zip(chunks, scores):
            ranked.append({
                "document": chunk["document"],
                "section": chunk["section"],
                "chunk_id": chunk["chunk_id"],
                "dense_rank": chunk["dense_rank"],
                "cross_encoder_score": float(score),
                "relevance_grade": chunk["relevance_grade"],
            })

        ranked.sort(
            key=lambda x: x["cross_encoder_score"],
            reverse=True,
        )

        for rank, chunk in enumerate(ranked, start=1):
            chunk["rank"] = rank

        metrics = calculate_metrics(ranked, chunks, EVAL_K)

        per_question.append({
            "question_id": qid,
            "question": query,
            "metrics": metrics,
            "top5": ranked[:EVAL_K],
        })

        print(
            f"{qid}: "
            f"nDCG@5={metrics['ndcg_at_5']:.4f} | "
            f"P@5={metrics['precision_at_5']:.4f}"
        )

    return {
        "summary": summarize(per_question),
        "per_question": per_question,
        "total_pairs": total_pairs,
        "total_latency_seconds": round(total_latency, 3),
        "mean_latency_per_question_seconds": round(
            total_latency / len(dataset), 3
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("HOLDOUT CROSSENCODER BOILERPLATE ABLATION")
    print("=" * 65)

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Questions: 24")
    print(f"Candidates per question: 50")
    print(f"Evaluation K: {EVAL_K}")

    dataset = build_dataset()

    # Report how much text the ablation actually removes.
    total_removed = sum(
        chunk["removed_chars"]
        for question in dataset
        for chunk in question["chunks"]
    )

    affected_chunks = sum(
        1
        for question in dataset
        for chunk in question["chunks"]
        if chunk["removed_chars"] > 0
    )

    print("\nAblation inspection:")
    print(f"Chunks affected: {affected_chunks}/1200")
    print(f"Characters removed: {total_removed}")

    if affected_chunks == 0:
        raise RuntimeError(
            "No boilerplate was removed. Check exact sentence matches."
        )

    print("\nLoading CrossEncoder...")
    model = CrossEncoder(
        MODEL_NAME,
        max_length=MAX_LENGTH,
        device=DEVICE,
    )

    print("\nRunning ORIGINAL text variant...")
    original = score_variant(
        model,
        dataset,
        "original_text",
    )

    print("\nRunning CLEANED text variant...")
    cleaned = score_variant(
        model,
        dataset,
        "cleaned_text",
    )

    metric_names = [
        "precision_at_5",
        "recall_at_5",
        "mrr_at_5",
        "ndcg_at_5",
    ]

    deltas = {}

    for metric in metric_names:
        original_value = original["summary"][metric]
        cleaned_value = cleaned["summary"][metric]

        deltas[metric] = round(
            cleaned_value - original_value,
            6,
        )

    # Per-question nDCG changes.
    original_by_id = {
        item["question_id"]: item
        for item in original["per_question"]
    }

    cleaned_by_id = {
        item["question_id"]: item
        for item in cleaned["per_question"]
    }

    question_deltas = []

    for qid in original_by_id:
        before = original_by_id[qid]["metrics"]["ndcg_at_5"]
        after = cleaned_by_id[qid]["metrics"]["ndcg_at_5"]

        question_deltas.append({
            "question_id": qid,
            "original_ndcg_at_5": before,
            "cleaned_ndcg_at_5": after,
            "delta": round(after - before, 6),
        })

    question_deltas.sort(
        key=lambda x: x["delta"]
    )

    output = {
        "metadata": {
            "experiment": "holdout_boilerplate_ablation_v1",
            "model": MODEL_NAME,
            "device": DEVICE,
            "questions": len(dataset),
            "candidate_depth": 50,
            "evaluation_k": EVAL_K,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "grading_source": str(GRADES_PATH),
            "candidate_source": str(CANDIDATES_PATH),
            "removed_boilerplate": BOILERPLATE,
            "affected_chunks": affected_chunks,
            "total_chunks": 1200,
            "characters_removed": total_removed,
            "grading_status": "provisional_llm_assisted_human_review_required",
        },
        "original_text": original,
        "cleaned_text": cleaned,
        "metric_deltas_cleaned_minus_original": deltas,
        "per_question_ndcg_deltas": question_deltas,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("ABLATION RESULTS")
    print("=" * 65)

    print("\nMetric comparison:")
    print(
        f"{'Metric':<20}"
        f"{'Original':>12}"
        f"{'Cleaned':>12}"
        f"{'Delta':>12}"
    )

    for metric in metric_names:
        print(
            f"{metric:<20}"
            f"{original['summary'][metric]:>12.4f}"
            f"{cleaned['summary'][metric]:>12.4f}"
            f"{deltas[metric]:>+12.4f}"
        )

    print("\nLargest nDCG regressions/improvements:")
    for item in question_deltas:
        print(
            f"{item['question_id']}: "
            f"{item['delta']:+.4f}"
        )

    print(f"\nOriginal latency: "
          f"{original['total_latency_seconds']:.2f}s")

    print(f"Cleaned latency: "
          f"{cleaned['total_latency_seconds']:.2f}s")

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
