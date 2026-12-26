import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / "evals/datasets/retrieval_benchmark_v1.json"

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 512
TARGETS = {"FP-013", "FP-015"}

def main():
    benchmark = json.loads(BENCHMARK_PATH.read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    for question in benchmark["questions"]:
        if question["id"] not in TARGETS:
            continue

        print("\n" + "=" * 100)
        print(question["id"], question["question"])

        candidates = sorted(
            question["candidates"],
            key=lambda c: c["reranked_rank"]
        )[:10]

        for candidate in candidates:
            encoded = tokenizer(
                question["question"],
                candidate["text"],
                truncation=False,
                add_special_tokens=True,
            )

            total_tokens = len(encoded["input_ids"])

            truncated = tokenizer(
                question["question"],
                candidate["text"],
                truncation=True,
                max_length=MAX_LENGTH,
                add_special_tokens=True,
            )

            retained_tokens = len(truncated["input_ids"])

            print(
                f"\nRank {candidate['reranked_rank']:>2} | "
                f"Grade {candidate['relevance_grade']} | "
                f"Tokens {total_tokens:>4} | "
                f"Retained {retained_tokens:>3} | "
                f"Truncated: {total_tokens > retained_tokens}"
            )

            print(
                f"{candidate['document']} | "
                f"{candidate['section']} | "
                f"Chunk {candidate['chunk_id']}"
            )

            if total_tokens > retained_tokens:
                print("Original text ending:")
                print(candidate["text"][-500:])

if __name__ == "__main__":
    main()
