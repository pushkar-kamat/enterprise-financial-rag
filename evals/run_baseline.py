
import json
from pathlib import Path

from evals.adapters.rag_adapter import run_baseline_for_evaluation


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evals/datasets/financial_policy_qa.json"
OUTPUT_PATH = ROOT / "evals/results/baseline_results.json"


def main():
    dataset = json.loads(DATASET_PATH.read_text())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Resume safely if previous results exist.
    if OUTPUT_PATH.exists():
        results = json.loads(OUTPUT_PATH.read_text())
    else:
        results = []

    completed_ids = {
        result["id"]
        for result in results
        if result.get("status") == "success"
    }

    for index, case in enumerate(dataset, start=1):
        case_id = case["id"]

        if case_id in completed_ids:
            print(f"[{index}/{len(dataset)}] {case_id}: already completed")
            continue

        print(f"[{index}/{len(dataset)}] {case_id}: {case['question']}")

        try:
            output = run_baseline_for_evaluation(
                question=case["question"],
                top_k=5,
            )

            result = {
                "id": case_id,
                "question": case["question"],
                "category": case["category"],
                "difficulty": case["difficulty"],
                "expected_answer": case["expected_answer"],
                "relevant_documents": case["relevant_documents"],
                "relevant_sections": case["relevant_sections"],
                "relevant_chunk_ids": case["relevant_chunk_ids"],
                "answerable": case["answerable"],
                "actual_answer": output["answer"],
                "retrieval_context": output["retrieval_context"],
                "retrieved_sources": output["sources"],
                "model": output["model"],
                "provider": output["provider"],
                "status": "success",
            }

        except Exception as exc:
            result = {
                "id": case_id,
                "question": case["question"],
                "status": "error",
                "error": str(exc),
            }
            print(f"ERROR: {exc}")

        # Save after every question.
        results = [
            item for item in results
            if item["id"] != case_id
        ]
        results.append(result)

        OUTPUT_PATH.write_text(
            json.dumps(results, indent=2, ensure_ascii=False)
        )

    successful = sum(
        result.get("status") == "success"
        for result in results
    )
    failed = len(dataset) - successful

    print("\n" + "=" * 45)
    print(f"Total questions: {len(dataset)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Results: {OUTPUT_PATH}")
    print("=" * 45)


if __name__ == "__main__":
    main()
