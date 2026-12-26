
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = ROOT / "evals"

DATASETS = EVALS_DIR / "datasets"
RESULTS = EVALS_DIR / "results"

TOP5_PATH = DATASETS / "evidence_relevance_v2.json"
ADDITIONAL_PATH = DATASETS / "evidence_relevance_v3_pending.json"
RANKING_PATH = RESULTS / "rerank_comparison.json"
OUTPUT_PATH = DATASETS / "retrieval_benchmark_v1.json"

EXPECTED_QUESTIONS = 20
EXPECTED_CANDIDATES_PER_QUESTION = 20
VALID_GRADES = {0, 1, 2}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def identity(question_id, candidate):
    return (
        question_id,
        candidate["document"],
        str(candidate["chunk_id"]),
    )


def build_judgment_map(*datasets):
    judgments = {}

    for dataset in datasets:
        for question in dataset:
            qid = question["id"]

            for candidate in question["chunks"]:
                key = identity(qid, candidate)

                if key in judgments:
                    raise ValueError(f"Duplicate judgment: {key}")

                grade = candidate.get("relevance_grade")

                if grade not in VALID_GRADES:
                    raise ValueError(
                        f"Invalid or missing grade for {key}: {grade}"
                    )

                judgments[key] = {
                    "relevance_grade": grade,
                    "reason": candidate.get("reason", ""),
                }

    return judgments


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Move it or rename it before rebuilding."
        )

    top5 = load_json(TOP5_PATH)
    additional = load_json(ADDITIONAL_PATH)
    ranking_data = load_json(RANKING_PATH)

    judgments = build_judgment_map(top5, additional)
    ranking_questions = ranking_data["questions"]

    if len(ranking_questions) != EXPECTED_QUESTIONS:
        raise ValueError("Unexpected number of ranking questions.")

    benchmark_questions = []
    seen_candidates = set()
    grade_counts = Counter()

    for question in ranking_questions:
        qid = question["id"]
        candidates = question["all_candidates"]

        if len(candidates) != EXPECTED_CANDIDATES_PER_QUESTION:
            raise ValueError(f"{qid}: expected 20 candidates.")

        dense_ranks = [c["dense_rank"] for c in candidates]
        reranked_ranks = [c["reranked_rank"] for c in candidates]

        expected_ranks = list(range(1, 21))

        if sorted(dense_ranks) != expected_ranks:
            raise ValueError(f"{qid}: invalid dense ranking positions.")

        if sorted(reranked_ranks) != expected_ranks:
            raise ValueError(f"{qid}: invalid reranked positions.")

        benchmark_candidates = []

        for candidate in candidates:
            key = identity(qid, candidate)

            if key in seen_candidates:
                raise ValueError(f"Duplicate ranked candidate: {key}")

            seen_candidates.add(key)

            if key not in judgments:
                raise ValueError(f"Missing human judgment: {key}")

            judgment = judgments[key]
            grade = judgment["relevance_grade"]
            grade_counts[grade] += 1

            benchmark_candidates.append({
                "document": candidate["document"],
                "section": candidate["section"],
                "chunk_id": candidate["chunk_id"],
                "text": candidate["text"],
                "dense_rank": candidate["dense_rank"],
                "reranked_rank": candidate["reranked_rank"],
                "dense_score": candidate["dense_score"],
                "reranker_score": candidate["reranker_score"],
                "relevance_grade": grade,
                "reason": judgment["reason"],
            })

        benchmark_candidates.sort(key=lambda c: c["dense_rank"])

        benchmark_questions.append({
            "id": qid,
            "question": question["question"],
            "candidates": benchmark_candidates,
        })

    if len(seen_candidates) != len(judgments):
        raise ValueError(
            "Some human judgments do not map to ranking candidates."
        )

    benchmark = {
        "metadata": {
            "benchmark_id": "financial_policy_retrieval_v1",
            "version": "1.0.0",
            "description": (
                "Human-graded top-20 candidate benchmark for comparing "
                "dense retrieval against reranked retrieval."
            ),
            "question_count": len(benchmark_questions),
            "candidates_per_question": EXPECTED_CANDIDATES_PER_QUESTION,
            "total_judgments": len(seen_candidates),
            "grade_definitions": {
                "0": "Irrelevant",
                "1": "Partially or contextually relevant",
                "2": "Direct supporting evidence",
            },
            "ranking_methods": ["dense", "reranked"],
            "candidate_pool_scope": "Top-20 candidates from the original retrieval comparison.",
            "source_files": [
                "datasets/evidence_relevance_v2.json",
                "datasets/evidence_relevance_v3_pending.json",
                "results/rerank_comparison.json",
            ],
        },
        "summary": {
            "grade_distribution": {
                str(grade): grade_counts[grade]
                for grade in sorted(VALID_GRADES)
            },
        },
        "questions": benchmark_questions,
    }

    OUTPUT_PATH.write_text(
        json.dumps(benchmark, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Benchmark created successfully.")
    print("Output:", OUTPUT_PATH)
    print("Questions:", len(benchmark_questions))
    print("Candidates:", len(seen_candidates))
    print("Grade distribution:", dict(grade_counts))
    print("File size:", f"{OUTPUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
