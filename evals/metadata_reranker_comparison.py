import json
from pathlib import Path
from statistics import mean

import torch
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = ROOT / "evals/datasets/retrieval_benchmark_v1.json"
OUTPUT_PATH = ROOT / "evals/results/metadata_reranker_comparison_v1.json"

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 512
BATCH_SIZE = 8
K_VALUES = (1, 3, 5, 10, 20)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def metadata_enriched_text(candidate):
    return (
        f"Document: {candidate['document']}\n"
        f"Section: {candidate['section']}\n"
        f"Passage:\n{candidate['text']}"
    )


def dcg(grades, k):
    return sum(
        (2 ** grade - 1) / __import__("math").log2(rank + 1)
        for rank, grade in enumerate(grades[:k], start=1)
    )


def calculate_metrics(ranked_candidates):
    grades = [c["relevance_grade"] for c in ranked_candidates]

    results = {}

    for k in K_VALUES:
        top = grades[:k]

        relevant_any = sum(grade >= 1 for grade in top)
        relevant_direct = sum(grade == 2 for grade in top)

        total_any = sum(grade >= 1 for grade in grades)
        total_direct = sum(grade == 2 for grade in grades)

        first_any = next(
            (i for i, grade in enumerate(grades[:k], start=1) if grade >= 1),
            None,
        )
        first_direct = next(
            (i for i, grade in enumerate(grades[:k], start=1) if grade == 2),
            None,
        )

        ideal_grades = sorted(grades, reverse=True)

        results[f"precision_any_at_{k}"] = relevant_any / k
        results[f"precision_direct_at_{k}"] = relevant_direct / k

        results[f"recall_any_at_{k}"] = (
            relevant_any / total_any if total_any else 0.0
        )
        results[f"recall_direct_at_{k}"] = (
            relevant_direct / total_direct if total_direct else 0.0
        )

        results[f"mrr_any_at_{k}"] = (
            1.0 / first_any if first_any else 0.0
        )
        results[f"mrr_direct_at_{k}"] = (
            1.0 / first_direct if first_direct else 0.0
        )

        ideal_dcg = dcg(ideal_grades, k)
        results[f"ndcg_at_{k}"] = (
            dcg(grades, k) / ideal_dcg if ideal_dcg else 0.0
        )

    return results


def macro_average(per_question):
    metric_names = next(iter(per_question.values())).keys()

    return {
        metric: mean(
            values[metric] for values in per_question.values()
        )
        for metric in metric_names
    }


def rank_candidates(candidates, scores):
    ranked = []

    for original_index, (candidate, score) in enumerate(
        zip(candidates, scores)
    ):
        ranked.append({
            "original_index": original_index,
            "document": candidate["document"],
            "section": candidate["section"],
            "chunk_id": candidate["chunk_id"],
            "relevance_grade": candidate["relevance_grade"],
            "dense_rank": candidate["dense_rank"],
            "reranker_score": float(score),
        })

    ranked.sort(
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    for rank, candidate in enumerate(ranked, start=1):
        candidate["rank"] = rank

    return ranked


def main():
    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))

    questions = benchmark["questions"]

    print("========== METADATA RERANKER A/B EXPERIMENT ==========")
    print("Questions:", len(questions))
    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)
    print("Max length:", MAX_LENGTH)

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading cross-encoder...")
    reranker = CrossEncoder(
        MODEL_NAME,
        max_length=MAX_LENGTH,
        device=DEVICE,
    )

    baseline_pairs = []
    enriched_pairs = []
    pair_metadata = []
    token_stats = {
        "baseline": [],
        "metadata_enriched": [],
    }

    for question in questions:
        query = question["question"]

        for candidate in question["candidates"]:
            baseline_text = candidate["text"]
            enriched_text = metadata_enriched_text(candidate)

            baseline_pairs.append((query, baseline_text))
            enriched_pairs.append((query, enriched_text))

            pair_metadata.append({
                "question_id": question["id"],
                "candidate": candidate,
            })

            for variant, passage in (
                ("baseline", baseline_text),
                ("metadata_enriched", enriched_text),
            ):
                encoded = tokenizer(
                    query,
                    passage,
                    truncation=False,
                    add_special_tokens=True,
                )

                token_count = len(encoded["input_ids"])

                token_stats[variant].append({
                    "question_id": question["id"],
                    "chunk_id": candidate["chunk_id"],
                    "tokens": token_count,
                    "exceeds_max_length": token_count > MAX_LENGTH,
                })

    print("\nTotal candidate pairs:", len(baseline_pairs))

    print("\nScoring baseline inputs...")
    baseline_scores = reranker.predict(
        baseline_pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
    )

    print("\nScoring metadata-enriched inputs...")
    enriched_scores = reranker.predict(
        enriched_pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
    )

    per_question = {
        "baseline": {},
        "metadata_enriched": {},
    }

    detailed_results = []

    for question in questions:
        qid = question["id"]
        candidates = question["candidates"]

        indices = [
            i for i, item in enumerate(pair_metadata)
            if item["question_id"] == qid
        ]

        baseline_ranked = rank_candidates(
            candidates,
            [baseline_scores[i] for i in indices],
        )

        enriched_ranked = rank_candidates(
            candidates,
            [enriched_scores[i] for i in indices],
        )

        per_question["baseline"][qid] = calculate_metrics(
            baseline_ranked
        )
        per_question["metadata_enriched"][qid] = calculate_metrics(
            enriched_ranked
        )

        detailed_results.append({
            "id": qid,
            "question": question["question"],
            "baseline_top5": baseline_ranked[:5],
            "metadata_enriched_top5": enriched_ranked[:5],
            "baseline_direct_evidence_ranks": [
                c["rank"] for c in baseline_ranked
                if c["relevance_grade"] == 2
            ],
            "metadata_enriched_direct_evidence_ranks": [
                c["rank"] for c in enriched_ranked
                if c["relevance_grade"] == 2
            ],
        })

    summary = {
        "baseline": macro_average(per_question["baseline"]),
        "metadata_enriched": macro_average(
            per_question["metadata_enriched"]
        ),
    }

    delta = {
        metric: (
            summary["metadata_enriched"][metric]
            - summary["baseline"][metric]
        )
        for metric in summary["baseline"]
    }

    report = {
        "configuration": {
            "model": MODEL_NAME,
            "device": DEVICE,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "candidate_count": len(pair_metadata),
            "input_variants": {
                "baseline": "Question + chunk text",
                "metadata_enriched": (
                    "Question + document name + section name + chunk text"
                ),
            },
            "benchmark": "retrieval_benchmark_v1.json",
        },
        "token_diagnostics": {
            variant: {
                "candidate_count": len(values),
                "truncated_candidate_count": sum(
                    item["exceeds_max_length"] for item in values
                ),
                "maximum_tokens": max(
                    item["tokens"] for item in values
                ),
                "mean_tokens": mean(
                    item["tokens"] for item in values
                ),
            }
            for variant, values in token_stats.items()
        },
        "summary": summary,
        "delta_metadata_enriched_minus_baseline": delta,
        "per_question": per_question,
        "questions": detailed_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== A/B RESULTS ==========")

    for metric in (
        "mrr_direct_at_5",
        "ndcg_at_5",
        "precision_direct_at_5",
        "recall_direct_at_5",
    ):
        baseline = summary["baseline"][metric]
        enriched = summary["metadata_enriched"][metric]

        print(
            f"{metric:28} "
            f"Baseline: {baseline:.4f} | "
            f"Enriched: {enriched:.4f} | "
            f"Delta: {delta[metric]:+.4f}"
        )

    print("\n========== TOKEN DIAGNOSTICS ==========")

    for variant, stats in report["token_diagnostics"].items():
        print(
            f"{variant}: "
            f"max={stats['maximum_tokens']}, "
            f"mean={stats['mean_tokens']:.1f}, "
            f"truncated={stats['truncated_candidate_count']}"
        )

    print("\n========== TARGET QUESTION COMPARISON ==========")

    for item in detailed_results:
        if item["id"] not in {"FP-013", "FP-015"}:
            continue

        print(f"\n{item['id']}")

        print(
            "Baseline direct evidence ranks:",
            item["baseline_direct_evidence_ranks"],
        )
        print(
            "Metadata-enriched direct evidence ranks:",
            item["metadata_enriched_direct_evidence_ranks"],
        )

    print("\nReport saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
