"""Compare evidence-preserving retrieval strategies, entirely offline.
Requires evals/benchmark_evidence_recovery_v1.py from the preceding experiment.
Run via python -m evals.benchmark_evidence_preservation_v1.
"""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

if __package__:
    from . import benchmark_evidence_recovery_v1 as prev
else:
    import benchmark_evidence_recovery_v1 as prev

DEPTHS = (20, 50)


def union(*rankings, limit=None):
    """Stable chunk-key deduplication, with priority given to earlier lists."""
    out = []
    seen = set()
    for rows in rankings:
        for row in rows:
            k = prev.key(row)
            if k not in seen:
                out.append(row)
                seen.add(k)
                if limit is not None and len(out) == limit:
                    return out
    return out


def fixed_mix(dense, reranked, n_dense, size=5):
    """Reserve dense slots; fill remaining slots from reranked order."""
    return union(dense[:n_dense], reranked, dense, limit=size)


def rrf(dense, reranked, size=5, k=60, pool=10):
    """Reciprocal rank fusion over two top-pool lists, stable ties."""
    scores = {}
    rows = {}
    for ranking in (dense[:pool], reranked[:pool]):
        for rank, row in enumerate(ranking, 1):
            ident = prev.key(row)
            scores[ident] = scores.get(ident, 0.0) + 1 / (k + rank)
            rows[ident] = row
    dense_rank = {prev.key(r): i for i, r in enumerate(dense, 1)}
    rerank_rank = {prev.key(r): i for i, r in enumerate(reranked, 1)}
    return [
        rows[ident]
        for ident in sorted(
            scores,
            key=lambda i: (
                -scores[i],
                dense_rank.get(i, 9999),
                rerank_rank.get(i, 9999),
            ),
        )[:size]
    ]


def self_test():
    def row(i, doc="D"):
        return {"document": doc, "section": "S", "chunk_id": i, "text": str(i)}

    d = [row(i) for i in range(1, 11)]
    r = [row(i) for i in (9, 8, 7, 6, 5, 4, 3, 2, 1, 10)]
    assert [x["chunk_id"] for x in union(d[:5], r[:5])] == [1, 2, 3, 4, 5, 9, 8, 7, 6]
    assert [x["chunk_id"] for x in fixed_mix(d, r, 2)] == [1, 2, 9, 8, 7]
    assert [x["chunk_id"] for x in fixed_mix(d, d, 3)] == [1, 2, 3, 4, 5]
    assert len(union([row(1)], [row(1, "Other")])) == 2
    fused = rrf(d, r)
    assert len(fused) == 5 and len({prev.key(x) for x in fused}) == 5
    assert fused == rrf(d, r)
    print(
        "PASS: stable deduplication, fixed budgets, deterministic fusion, document-scoped IDs"
    )


def candidates_to_strategies(dense, ranked_by_depth):
    result = {"dense_top5": dense[:5], "dense_top10": dense[:10]}
    for depth, ranked in ranked_by_depth.items():
        prefix = f"rerank{depth}"
        result[prefix + "_top5"] = ranked[:5]
        result[prefix + "_top10"] = ranked[:10]
        result[prefix + "_union_dense5_rerank5"] = union(dense[:5], ranked[:5])
        result[prefix + "_mix_dense2_to5"] = fixed_mix(dense, ranked, 2)
        result[prefix + "_mix_dense3_to5"] = fixed_mix(dense, ranked, 3)
        result[prefix + "_rrf_top5"] = rrf(dense, ranked)
    return result


def measure(selected, refs, history, items):
    # Reference data used ONLY after candidate selection.
    record = prev.evaluate(selected, selected, refs, history, items, 0.0)
    record.pop("latency_seconds")
    record["selected_chunks"] = record.pop("top5")
    record["context_chunks"] = len(selected)
    record["context_text_characters"] = sum(len(r["text"]) for r in selected)
    record["net_reference_gain"] = (
        record["missing_recovered"] - record["old_evidence_lost"]
    )
    return record


def summarize(records):
    # Use preceding experiment's exact formulas, except no artificial per-strategy runtime.
    s = prev.summarize([{**r, "latency_seconds": 0.0} for r in records])
    s.pop("mean_seconds")
    for key in ("context_chunks", "context_text_characters", "net_reference_gain"):
        s["mean_" + key] = mean(r[key] for r in records)
    s["max_context_chunks"] = max(r["context_chunks"] for r in records)
    s["total_net_reference_gain"] = sum(r["net_reference_gain"] for r in records)
    s["questions_losing_old_evidence"] = sum(
        r["old_evidence_lost"] > 0 for r in records
    )
    return s


def run(inputs):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from sentence_transformers import CrossEncoder
    from qdrant_client import QdrantClient
    from financial_rag.embeddings.model import embedding_model

    path = prev.ROOT / "data/qdrant_local"
    prev.require(path.is_dir(), f"Missing local Qdrant path: {path}")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CrossEncoder(prev.MODEL, max_length=512, device=device)

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    def retrieve(client, question):
        vector = embedding_model.encode(question, normalize_embeddings=True).tolist()
        points = client.query_points(
            collection_name=prev.COLLECTION, query=vector, limit=50, with_payload=True
        ).points
        rows = [dict(p.payload or {}) for p in points]
        prev.require(
            len(rows) == 50 and len({prev.key(r) for r in rows}) == 50, "Invalid top50"
        )
        prev.require(
            all(
                r.get("text") and r.get("document") and r.get("chunk_id") is not None
                for r in rows
            ),
            "Missing payload",
        )
        return rows

    def rerank(question, rows):
        values = [
            float(s)
            for s in model.predict(
                [(question, r["text"]) for r in rows],
                batch_size=8,
                show_progress_bar=False,
            )
        ]
        prev.require(
            len(values) == len(rows) and all(math.isfinite(x) for x in values),
            "Invalid scores",
        )
        return [
            r for r, s in sorted(zip(rows, values), key=lambda p: p[1], reverse=True)
        ]

    client = QdrantClient(path=str(path))
    details = {}
    try:
        prev.require(
            client.count(collection_name=prev.COLLECTION, exact=True).count == 279,
            "Collection drift",
        )
        first = next(iter(inputs.values()))[0]["question"]
        rerank(first, retrieve(client, first)[:20])
        sync()
        print("Warmup complete, device=" + device)
        for idx, (qid, (case, history, refs, items)) in enumerate(inputs.items(), 1):
            question = case["question"]
            sync()
            start = perf_counter()
            dense = retrieve(client, question)
            sync()
            stages = {"embedding_and_dense_top50_seconds": perf_counter() - start}
            prev.require(
                [prev.key(r) for r in dense[:5]] == [prev.key(r) for r in history],
                qid + ": historical top5 drift",
            )
            prev.require(
                all(
                    prev.norm(a["text"]) == prev.norm(b["text"])
                    for a, b in zip(dense, history)
                ),
                qid + ": chunk text drift",
            )
            for a, b in items:
                rank = prev.best_rank(dense, a)
                expected = b["best_rank"] if b["best_rank"] <= 50 else None
                prev.require(rank == expected, qid + ": audit rank drift")
                if rank is not None:
                    prev.require(
                        dense[rank - 1]["chunk_id"]
                        in {m["chunk_id"] for m in a["matching_chunks"]},
                        qid + ": audit chunk mismatch",
                    )
            ranked = {}
            # Alternate order to reduce fixed ordering effects; selection uses no labels.
            for depth in DEPTHS if idx % 2 else DEPTHS[::-1]:
                sync()
                start = perf_counter()
                ranked[depth] = rerank(question, dense[:depth])
                sync()
                stages[f"cross_encoder_top{depth}_seconds"] = perf_counter() - start
            configs = candidates_to_strategies(dense, ranked)
            results = {}
            for label, selected in configs.items():
                limit = 10 if ("top10" in label or "union" in label) else 5
                prev.require(
                    0 < len(selected) <= limit
                    and len({prev.key(r) for r in selected}) == len(selected),
                    qid + ": selection invalid",
                )
                m = measure(selected, refs, history, items)
                if "union" in label:
                    prev.require(
                        m["old_evidence_lost"] == 0,
                        qid + ": union dropped historical evidence",
                    )
                results[label] = m
            details[qid] = {"stages": stages, "configurations": results}
            print(
                f"[{idx}/{len(inputs)}] {qid}: "
                + ", ".join(
                    f"{k}={results[k]['references_found']}/{results[k]['references_total']}"
                    for k in (
                        "dense_top5",
                        "dense_top10",
                        "rerank20_mix_dense2_to5",
                        "rerank20_union_dense5_rerank5",
                        "rerank50_rrf_top5",
                    )
                ),
                flush=True,
            )
    finally:
        client.close()
    labels = sorted(next(iter(details.values()))["configurations"])
    summary = {
        k: summarize([x["configurations"][k] for x in details.values()]) for k in labels
    }
    timing = {
        k: mean(x["stages"][k] for x in details.values())
        for k in next(iter(details.values()))["stages"]
    }
    return {
        "device": device,
        "summary": summary,
        "shared_stage_mean_seconds": timing,
        "questions": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--corpus-audit", type=Path, default=prev.CORPUS)
    parser.add_argument("--rank-audit", type=Path, default=prev.RANKS)
    parser.add_argument(
        "--checkpoint", type=Path, default=prev.BASE / "checkpoint.json"
    )
    parser.add_argument("--queue", type=Path, default=prev.BASE / "review_queue.json")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    paths = (args.corpus_audit, args.rank_audit, args.checkpoint, args.queue)
    inputs = prev.load_inputs(*paths)
    if args.validate_only:
        print(
            "PASS: 18 questions; 14 configurations per question; no model imports or API calls."
        )
        return
    report = run(inputs)
    report["configuration"] = {
        "collection": prev.COLLECTION,
        "points": 279,
        "reranker": prev.MODEL,
        "reranker_max_length": 512,
        "batch_size": 8,
        "candidate_depths": list(DEPTHS),
        "rrf_k": 60,
        "rrf_rank_pool": 10,
        "external_api_calls": 0,
        "input_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "helper_sha256": hashlib.sha256(Path(prev.__file__).read_bytes()).hexdigest(),
        "limitations": [
            "Failure-selected development subset; not an independent holdout.",
            "Exact reference excerpt coverage, not semantic sufficiency, correctness or citation entailment.",
            "Reference labels used only to score selected contexts; no oracle selection.",
            "Top-5 and top-10 dense selections are prefixes of one top-50 query per question; timing is shared stage time, not standalone strategy latency.",
            "Top-20 and top-50 cross-encoder passes timed independently, single warm run per question; not a load benchmark.",
            "Text character counts exclude prompt framing and are not tokens.",
            "Union may use up to 10 chunks; fixed mixes and fusion use only 5. Compare same-budget configurations separately.",
        ],
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = prev.OUT / f"evidence_preservation_v1_{stamp}.json"
    prev.OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2))
    print(
        "Shared stage mean seconds:",
        json.dumps(report["shared_stage_mean_seconds"], indent=2),
    )
    print(f"Report: {path}")
    print("External API calls: 0")


if __name__ == "__main__":
    main()
