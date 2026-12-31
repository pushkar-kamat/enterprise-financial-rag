import json
import time
from pathlib import Path
from types import SimpleNamespace

from financial_rag.llm.gemini import get_gemini_llm
from financial_rag.llm.router import extract_text
from financial_rag.rag.pipeline import (
    build_rag_prompt,
    format_context,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "evals/results/rerank_comparison.json"

OUTPUT_DIR = ROOT / "evals/results/paired_rag_v1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GENERATOR_MODEL = "gemini-3.1-flash-lite"

TOP_K = 5

# Start with one question.
# Change to None after the smoke test succeeds.
QUESTION_IDS = None


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    temporary_path = path.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    temporary_path.replace(path)


def build_context(candidates, rank_field):

    ranked = sorted(
        candidates,
        key=lambda candidate: candidate[rank_field],
    )[:TOP_K]

    results = []

    for candidate in ranked:
        payload = {
            "document": candidate["document"],
            "section": candidate["section"],
            "chunk_id": candidate["chunk_id"],
            "text": candidate["text"],
        }

        results.append(SimpleNamespace(payload=payload))

    return ranked, format_context(results)


def generate_answer(llm, question, context):

    prompt = build_rag_prompt(
        question=question,
        context=context,
    )

    response = llm.invoke(prompt)

    return extract_text(response)


def run_experiment():

    dataset = load_json(INPUT_PATH)

    questions = dataset["questions"]

    if QUESTION_IDS is not None:
        questions = [q for q in questions if q["id"] in QUESTION_IDS]

    if not questions:
        raise ValueError("No matching questions found.")

    llm = get_gemini_llm()

    strategies = {
        "dense": "dense_rank",
        "reranked": "reranked_rank",
    }

    for strategy, rank_field in strategies.items():
        output_path = OUTPUT_DIR / f"{strategy}_answers.json"

        if output_path.exists():
            records = load_json(output_path)
        else:
            records = []

        completed_ids = {
            record["question_id"] for record in records if record["status"] == "success"
        }

        for question in questions:
            question_id = question["id"]

            if question_id in completed_ids:
                print(f"Skipping {strategy} {question_id}")
                continue

            print(f"\nGenerating {strategy}: {question_id}")

            candidates = question["all_candidates"]

            ranked, context = build_context(
                candidates,
                rank_field,
            )

            start = time.perf_counter()

            try:
                answer = generate_answer(
                    llm,
                    question["question"],
                    context,
                )

                record = {
                    "question_id": question_id,
                    "question": question["question"],
                    "strategy": strategy,
                    "model": GENERATOR_MODEL,
                    "top_k": TOP_K,
                    "actual_answer": answer,
                    "retrieval_context": [item["text"] for item in ranked],
                    "sources": [
                        {
                            "document": item["document"],
                            "section": item["section"],
                            "chunk_id": item["chunk_id"],
                        }
                        for item in ranked
                    ],
                    "latency_seconds": round(time.perf_counter() - start, 3),
                    "status": "success",
                }

                print("Generation successful.")

            except Exception as exc:
                record = {
                    "question_id": question_id,
                    "question": question["question"],
                    "strategy": strategy,
                    "status": "failed",
                    "error": str(exc),
                }

                print(f"Generation failed: {exc}")

            # Replace previous failed attempt, if any.
            records = [r for r in records if r["question_id"] != question_id]

            records.append(record)

            save_json(output_path, records)

    print("\nExperiment generation completed.")


if __name__ == "__main__":
    run_experiment()
