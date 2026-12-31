"""Local, serial, stage-level RAG retrieval performance benchmark (no LLM API)."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import resource
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evals/datasets/financial_policy_qa.json"
QDRANT_PATH = ROOT / "data/qdrant_local"
OUT = ROOT / "evals/results/performance_evaluation_v1"
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
TOP_K = 5
BATCH_SIZE = 16
MAX_LENGTH = 512


def distribution(values):
    x = sorted(values)
    if not x:
        return None

    def percentile(p):
        rank = (len(x) - 1) * p
        lo = math.floor(rank)
        hi = math.ceil(rank)
        return x[lo] + (x[hi] - x[lo]) * (rank - lo)

    return {
        "n": len(x),
        "mean_seconds": statistics.mean(x),
        "p50_seconds": percentile(0.5),
        "p95_seconds": percentile(0.95),
        "p99_seconds": percentile(0.99),
        "min_seconds": min(x),
        "max_seconds": max(x),
        "std_seconds": statistics.stdev(x) if len(x) > 1 else 0,
    }


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2) if platform.system() == "Darwin" else rss / 1024


def atomic_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--warmup", type=int, default=2, help="warmup iterations per strategy"
    )
    parser.add_argument(
        "--collection",
        choices=("financial_policies_bge_large", "financial_policies_bge_large_v2"),
        default="financial_policies_bge_large",
    )
    parser.add_argument("--depths", nargs="+", type=int, default=[20, 50])
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not (
        1 <= args.limit <= 20
        and 1 <= args.repeats
        and args.warmup >= 1
        and len(set(args.depths)) == len(args.depths)
        and all(5 <= n <= 100 for n in args.depths)
    ):
        parser.error("invalid limit/repeats/warmup/depths")
    data = DATASET.read_bytes()
    questions = json.loads(data)
    if len(questions) != 20 or len({q["id"] for q in questions}) != 20:
        raise ValueError("Expected 20 unique financial policy questions")
    questions = sorted(questions, key=lambda q: q["id"])[: args.limit]
    configs = [("dense_top5", TOP_K, False)] + [
        (f"rerank_top{depth}_to5", depth, True) for depth in args.depths
    ]
    print(
        f"PASS: {len(questions)} questions, {len(configs)} configurations; {args.limit * args.repeats * len(configs)} measured retrievals.",
        flush=True,
    )
    if args.validate_only:
        print("No models loaded and no API requests made.")
        return
    if not QDRANT_PATH.is_dir():
        raise RuntimeError(
            "Local Qdrant directory missing; refusing to create a new store."
        )

    # Force local model cache use; no cloud provider or model download.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t = time.perf_counter()
    import torch
    from sentence_transformers import CrossEncoder
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    library_import = time.perf_counter() - t
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    def sync(dev):
        name = str(dev)
        if name.startswith("mps"):
            torch.mps.synchronize()
        elif name.startswith("cuda"):
            torch.cuda.synchronize(dev)

    def timed(fn, dev=None):
        if dev is not None:
            sync(dev)
        start = time.perf_counter()
        result = fn()
        if dev is not None:
            sync(dev)
        return result, time.perf_counter() - start

    # Connect directly without calling project module that auto-creates collections.
    # Qdrant local uses an exclusive storage lock; do not run another store client.
    client, db_init = timed(lambda: QdrantClient(path=str(QDRANT_PATH)))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = OUT / f"local_retrieval_performance_v1_{stamp}.json"
    report = {
        "schema_version": 1,
        "status": "running",
        "metadata": {
            "timestamp_utc": stamp,
            "dataset_sha256": hashlib.sha256(data).hexdigest(),
            "questions": [q["id"] for q in questions],
            "repeats": args.repeats,
            "warmup_per_strategy": args.warmup,
            "collection": args.collection,
            "embedding_model": EMBED_MODEL,
            "reranker_model": RERANK_MODEL,
            "reranker_max_length": MAX_LENGTH,
            "reranker_batch_size": BATCH_SIZE,
            "candidate_depths": args.depths,
            "top_k": TOP_K,
            "seed": 42,
            "system": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "versions": {
                n: package_version(n)
                for n in ("torch", "sentence-transformers", "qdrant-client")
            },
            "method": "Serial, warm local retrieval, randomized per-repeat order. No authentication filter, LLM generation, HTTP, cache or concurrent user workload. SDK local data only. Offline model-cache loading required.",
            "percentiles": "Linear interpolation of measured samples; P99 unreliable at small n.",
            "memory": "Peak process RSS, not GPU unified-memory usage or current RSS.",
        },
        "startup_seconds": {"library_import": library_import, "qdrant_open": db_init},
        "records": [],
        "summary": {},
    }
    try:
        if not client.collection_exists(args.collection):
            raise RuntimeError(
                "Expected collection does not exist; refusing to modify store."
            )
        c = client.get_collection(args.collection)
        v = c.config.params.vectors
        if (
            not isinstance(v, VectorParams)
            or v.size != 1024
            or v.distance != Distance.COSINE
        ):
            raise ValueError("Collection vector dimensions/distance mismatch.")
        count = client.count(collection_name=args.collection, exact=True).count
        if count < max([TOP_K] + args.depths):
            raise ValueError("Not enough indexed points for requested candidate depth.")
        report["metadata"]["indexed_points"] = count
        t = time.perf_counter()
        from financial_rag.embeddings.model import embedding_model

        embed_init = time.perf_counter() - t
        emb_device = embedding_model.device
        reranker, rerank_init = timed(
            lambda: CrossEncoder(RERANK_MODEL, max_length=MAX_LENGTH, device=device)
        )
        sync(emb_device)
        sync(device)
        report["startup_seconds"].update(
            {
                "embedding_module_and_model_load": embed_init,
                "reranker_model_load": rerank_init,
            }
        )
        report["metadata"].update(
            {"embedding_device": str(emb_device), "reranker_device": device}
        )
        print(
            f"Collection: {args.collection}, {count} points | embedding: {emb_device} | reranker: {device}",
            flush=True,
        )

        def run(q, config):
            name, depth, use_rerank = config
            sync(emb_device)
            if use_rerank:
                sync(device)
            start = time.perf_counter()
            vector, embed_time = timed(
                lambda: embedding_model.encode(
                    q["question"], normalize_embeddings=True
                ).tolist(),
                emb_device,
            )
            points, search_time = timed(
                lambda: (
                    client.query_points(
                        collection_name=args.collection,
                        query=vector,
                        limit=depth,
                        with_payload=True,
                    ).points
                )
            )
            if len(vector) != 1024 or len(points) != depth:
                raise ValueError("Unexpected vector dimension or candidate count.")
            prep_time = score_time = sort_time = None
            if use_rerank:

                def prepare():
                    pairs = []
                    for point in points:
                        text = (point.payload or {}).get("text")
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError("Missing candidate text.")
                        pairs.append((q["question"], text))
                    return pairs

                pairs, prep_time = timed(prepare)
                scores, score_time = timed(
                    lambda: reranker.predict(
                        pairs, batch_size=BATCH_SIZE, show_progress_bar=False
                    ),
                    device,
                )

                def sort_scores():
                    if len(scores) != len(points):
                        raise ValueError("Score/candidate length mismatch")
                    values = [float(s) for s in scores]
                    if not all(math.isfinite(s) for s in values):
                        raise ValueError("Invalid cross-encoder score")
                    return [
                        p
                        for p, _ in sorted(
                            zip(points, values), key=lambda x: x[1], reverse=True
                        )[:TOP_K]
                    ]

                hits, sort_time = timed(sort_scores)
            else:
                hits = points[:TOP_K]
            end = time.perf_counter()
            return {
                "question_id": q["id"],
                "strategy": name,
                "candidate_count": len(points),
                "selected_count": len(hits),
                "embedding_seconds": embed_time,
                "vector_search_seconds": search_time,
                "rerank_preparation_seconds": prep_time,
                "rerank_scoring_seconds": score_time,
                "rerank_sort_seconds": sort_time,
                "retrieval_total_seconds": end - start,
                "peak_rss_mib": peak_rss_mib(),
            }

        for j in range(args.warmup):
            for config in configs:
                run(questions[j % len(questions)], config)
        print("Warmup complete (excluded from report samples).", flush=True)
        rng = random.Random(42)
        for r in range(1, args.repeats + 1):
            jobs = [(q, config) for q in questions for config in configs]
            rng.shuffle(jobs)
            for i, (q, config) in enumerate(jobs, 1):
                row = run(q, config)
                row["repeat"] = r
                report["records"].append(row)
                print(
                    f"repeat {r}/{args.repeats} {i}/{len(jobs)} {q['id']} {config[0]}: {row['retrieval_total_seconds']:.3f}s",
                    flush=True,
                )
            atomic_save(path, report)
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        )
        report["error_type"] = type(exc).__name__
        raise
    finally:
        for name, _, _ in configs:
            rows = [r for r in report["records"] if r["strategy"] == name]
            summary = {
                "samples": len(rows),
                "expected_samples": args.limit * args.repeats,
            }
            for field in (
                "embedding_seconds",
                "vector_search_seconds",
                "rerank_preparation_seconds",
                "rerank_scoring_seconds",
                "rerank_sort_seconds",
                "retrieval_total_seconds",
            ):
                summary[field] = distribution(
                    [r[field] for r in rows if r[field] is not None]
                )
            summary["serial_retrievals_per_second"] = (
                len(rows) / sum(r["retrieval_total_seconds"] for r in rows)
                if rows
                else None
            )
            report["summary"][name] = summary
        report["peak_process_rss_mib"] = peak_rss_mib()
        atomic_save(path, report)
        client.close()
        print("\nStartup seconds:", json.dumps(report["startup_seconds"], indent=2))
        for name, s in report["summary"].items():
            total = s["retrieval_total_seconds"]
            if total:
                print(
                    f"{name}: n={s['samples']} mean={total['mean_seconds']:.4f}s P50={total['p50_seconds']:.4f}s P95={total['p95_seconds']:.4f}s P99={total['p99_seconds']:.4f}s"
                )
        print("Peak process RSS MiB:", round(report["peak_process_rss_mib"], 2))
        print("Report:", path)


if __name__ == "__main__":
    main()
