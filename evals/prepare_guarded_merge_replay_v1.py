"""Freeze the installed guarded retrieval configuration on the synthetic FV benchmark.
No external model requests. Original Qdrant store is never opened by QdrantClient.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "evals/results/final_candidate_validation_v1/prepared_contexts_20261230T211518502998Z.json"
)
BASE_SHA = "b81fcca884cb0604c0f54901534b02e492b87bc32bf6d81afd0b3d239c23778a"
STAGE = ROOT / "backend/guarded_rag.py"
GUARD = ROOT / "src/financial_rag/rag/security_v1.py"
STAGE_SHA = "599aa4e7610c99449fbaf7143e28a1cdba78d6add9df294620919a238f6ed071"
GUARD_SHA = "ebf320ec2a4c17588b4802065bd6d81ce2a3de30f09b73d177e78b100bb1c3b2"
SOURCE = ROOT / "data/qdrant_local"
COLLECTION = "financial_policies_bge_large"
OUTPUT = ROOT / "evals/results/guarded_merge_replay_v1"
DOCS = {
    "01_Credit_Risk_Policy_CRP-001_v2.0.docx": 75,
    "02_Credit_Exception_Procedure_CEP-006_v1.3.docx": 60,
    "03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx": 57,
    "04_Loan_Origination_Policy_LOP-002_v2.3.docx": 87,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def norm(value):
    return " ".join(value.casefold().split())


def key(row):
    return (row["document"], row["section"], row["chunk_id"])


def comparable(row):
    return {k: row[k] for k in ("document", "section", "chunk_id", "text")}


def minimal(row):
    return {**comparable(row), "document_id": row["document_id"]}


def matches(row, ref):
    return (
        row["document"] == ref["document"]
        and row["section"] == ref["section"]
        and norm(ref["evidence"]) in norm(row["text"])
    )


def diagnostics(task, rows, catalog):
    result = []
    for old in task["reference_diagnostics"]:
        ref = old["reference"]
        ranks = [i for i, row in enumerate(rows, 1) if matches(row, ref)]
        eligible_ids = [
            e.evidence_id
            for e in catalog
            if matches({**rows[e.source_index - 1], "text": e.text}, ref)
        ]
        result.append(
            {
                "reference": ref,
                "indexed_matches": old["indexed_matches"],
                "old_top10_ranks": old["top10_ranks"],
                "selected_ranks": ranks,
                "eligible_evidence_ids": eligible_ids,
            }
        )
    return result


def summary(tasks):
    all_refs = [r for t in tasks for r in t["reference_diagnostics"]]
    old_count = sum(bool(r["old_top10_ranks"]) for r in all_refs)
    new_count = sum(bool(r["selected_ranks"]) for r in all_refs)
    retained = sum(bool(r["old_top10_ranks"] and r["selected_ranks"]) for r in all_refs)
    return {
        "questions": len(tasks),
        "reference_excerpts": len(all_refs),
        "dense_top10_reference_matches": old_count,
        "merge_top10_reference_matches": new_count,
        "merge_reference_matches_in_guard_catalog": sum(
            bool(r["eligible_evidence_ids"]) for r in all_refs
        ),
        "old_references_preserved": retained,
        "old_references_lost": old_count - retained,
        "new_references_recovered": new_count - retained,
        "fully_covered_questions": sum(
            all(r["selected_ranks"] for r in t["reference_diagnostics"]) for t in tasks
        ),
        "questions_screened": sum(bool(t["screen_reason"]) for t in tasks),
        "empty_catalogs": sum(t["eligible_excerpts"] == 0 for t in tasks),
        "dense_top10_reproduced": len(tasks),
        "mean_context_text_characters": sum(
            sum(len(r["text"]) for r in t["retrieved_rows"]) for t in tasks
        )
        / len(tasks),
        "mean_local_retrieval_and_rerank_seconds": sum(
            t["retrieval_seconds"] + t["rerank_seconds"] for t in tasks
        )
        / len(tasks),
    }


def load_inputs():
    for path, expected in ((BASE, BASE_SHA), (STAGE, STAGE_SHA), (GUARD, GUARD_SHA)):
        require(path.is_file(), f"Missing {path}")
        require(
            sha(path) == expected, f"Fingerprint differs: {path}. Stop and inspect."
        )
    data = json.loads(BASE.read_text())
    tasks = data["tasks"]
    require(data["metadata"]["collection"] == COLLECTION, "Collection mismatch")
    require(
        len(tasks) == 24
        and {t["id"] for t in tasks} == {f"FV-{i:03}" for i in range(1, 25)},
        "Question IDs mismatch",
    )
    require(
        sum(len(t["reference_diagnostics"]) for t in tasks) == 45,
        "Reference count mismatch",
    )
    require(
        sum(bool(r["top10_ranks"]) for t in tasks for r in t["reference_diagnostics"])
        == 38,
        "Baseline reference count mismatch",
    )
    for task in tasks:
        rows = task["retrieved_rows"]
        require(
            len(rows) == 10 and len({key(r) for r in rows}) == 10,
            "Invalid original context",
        )
        require(
            isinstance(task["question"], str) and bool(task["question"].strip()),
            "Invalid question",
        )
        for diag in task["reference_diagnostics"]:
            ref = diag["reference"]
            require(bool(norm(ref["evidence"])), "Empty reference")
            require(
                [i for i, r in enumerate(rows, 1) if matches(r, ref)]
                == diag["top10_ranks"],
                "Original reference ranks differ",
            )
    return data


def scan(client):
    from collections import Counter

    offset = None
    points = []
    while True:
        page, offset = client.scroll(
            collection_name=COLLECTION,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(page)
        if offset is None:
            break
    require(len(points) == 279, f"Expected 279 chunks, found {len(points)}")
    from backend.guarded_rag import payloads

    allowed = {p.payload.get("document_id") for p in points}
    require(
        all(type(i) is int and i > 0 for i in allowed), "Invalid document_id in corpus"
    )
    rows = []
    for i in range(0, len(points), 50):
        rows.extend(minimal(r) for r in payloads(points[i : i + 50], allowed))
    require(
        Counter(r["document"] for r in rows) == DOCS,
        "Unexpected document counts or names",
    )
    require(
        len({key(r) for r in rows}) == len(rows), "Duplicate document/section/chunk"
    )
    require(
        len({(r["document_id"], r["chunk_id"]) for r in rows}) == len(rows),
        "Duplicate ACL-scoped chunk IDs",
    )
    pairs = {(r["document_id"], r["document"]) for r in rows}
    require(
        len(pairs) == len(DOCS) == len(allowed), "Document identities not one-to-one"
    )
    rows.sort(key=lambda r: (r["document"], r["chunk_id"]))
    return rows, allowed


def check_corpus(data, corpus):
    by_key = {key(r): r for r in corpus}
    for task in data["tasks"]:
        for row in task["retrieved_rows"]:
            require(
                key(row) in by_key and comparable(by_key[key(row)]) == comparable(row),
                f"{task['id']}: frozen dense evidence differs from corpus",
            )
        for diag in task["reference_diagnostics"]:
            observed = {key(r) for r in corpus if matches(r, diag["reference"])}
            require(
                observed == {tuple(k) for k in diag["indexed_matches"]},
                f"{task['id']}: corpus reference matches changed",
            )
    return by_key


def save_new(report):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = OUTPUT / f"prepared_merge50_to10_{ts}.json"
    fd, tmp = tempfile.mkstemp(dir=OUTPUT, prefix=".merge-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, path)  # atomic publication; refuses overwrite
    finally:
        os.unlink(tmp)
    return path


def run(data):
    # Force cached local embedding/reranker loads; fail rather than download.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import portalocker
    from qdrant_client import QdrantClient, models

    require(
        SOURCE.is_dir() and (SOURCE / ".lock").is_file(),
        "Expected existing Qdrant local folder and lock file",
    )
    # Hold the existing Qdrant lock only while copying. If backend is open, stop.
    with tempfile.TemporaryDirectory(prefix="guarded-merge-") as tmp:
        copied = Path(tmp) / "qdrant"
        with (SOURCE / ".lock").open("r+b") as lock:
            try:
                portalocker.lock(lock, portalocker.LOCK_EX | portalocker.LOCK_NB)
            except portalocker.exceptions.LockException as exc:
                raise RuntimeError(
                    "Qdrant is in use. Stop the local backend and rerun."
                ) from exc
            try:
                require(
                    not any(p.is_symlink() for p in SOURCE.rglob("*")),
                    "Unexpected symlinks in local store; stop and inspect",
                )
                shutil.copytree(SOURCE, copied, ignore=shutil.ignore_patterns(".lock"))
            finally:
                portalocker.unlock(lock)
        print(
            "PASS: isolated Qdrant copy created; original store not opened by client.",
            flush=True,
        )
        client = QdrantClient(path=str(copied))
        try:
            require(
                client.collection_exists(COLLECTION),
                "Collection not found in isolated copy",
            )
            info = client.get_collection(COLLECTION)
            vectors = info.config.params.vectors
            require(
                isinstance(vectors, models.VectorParams)
                and vectors.size == 1024
                and vectors.distance == models.Distance.COSINE,
                "Vector configuration differs",
            )
            require(info.points_count == 279, "Unexpected point count")
            corpus, allowed = scan(client)
            by_key = check_corpus(data, corpus)
            print(
                "PASS: 279 chunks, four known documents, all frozen evidence and reference matches reconciled.",
                flush=True,
            )
            from backend import guarded_rag as stage
            from financial_rag.rag import security_v1 as guard
            from financial_rag.embeddings.model import embedding_model

            require(
                (stage.CANDIDATE_K, stage.DENSE_KEEP, stage.FINAL_K) == (50, 5, 10),
                "Stage configuration changed",
            )
            # Warm up without counting model initialization in measured samples.
            embedding_model.encode(
                data["tasks"][0]["question"], normalize_embeddings=True
            )
            stage.rerank_scores(data["tasks"][0]["question"], corpus[:2])
            results = []
            for i, task in enumerate(data["tasks"], 1):
                start = time.perf_counter()
                vector = embedding_model.encode(
                    task["question"], normalize_embeddings=True
                ).tolist()
                points = client.query_points(
                    collection_name=COLLECTION,
                    query=vector,
                    limit=stage.CANDIDATE_K,
                    with_payload=True,
                    query_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchAny(any=sorted(allowed)),
                            )
                        ]
                    ),
                ).points
                rows = [minimal(r) for r in stage.payloads(points, allowed)]
                retrieval_s = time.perf_counter() - start
                require(len(rows) == 50, f"{task['id']}: expected 50 candidates")
                require(
                    all(by_key.get(key(r)) == r for r in rows),
                    f"{task['id']}: candidate payload differs from scanned corpus",
                )
                require(
                    [comparable(r) for r in rows[:10]] == task["retrieved_rows"],
                    f"{task['id']}: historical dense top10 not reproduced; no replay written",
                )
                start = time.perf_counter()
                scores = [float(s) for s in stage.rerank_scores(task["question"], rows)]
                selected = stage.merge_ranked(rows, scores)
                rerank_s = time.perf_counter() - start
                require(
                    len(selected) == 10 and selected[:5] == rows[:5],
                    "Merge budget or dense prefix mismatch",
                )
                catalog = guard.evidence_catalog(selected)
                refs = diagnostics(task, selected, catalog)
                result = {
                    "id": task["id"],
                    "question": task["question"],
                    "retrieved_rows": selected,
                    "candidate_ranking": [
                        {
                            "document_id": r["document_id"],
                            "chunk_id": r["chunk_id"],
                            "dense_rank": j,
                            "rerank_score": score,
                        }
                        for j, (r, score) in enumerate(zip(rows, scores), 1)
                    ],
                    "retrieval_seconds": round(retrieval_s, 6),
                    "rerank_seconds": round(rerank_s, 6),
                    "screen_reason": guard.screen_question(task["question"]),
                    "eligible_excerpts": len(catalog),
                    "catalog_sha256": digest(
                        [
                            {
                                "id": e.evidence_id,
                                "source": e.source_index,
                                "text": e.text,
                            }
                            for e in catalog
                        ]
                    ),
                    "reference_diagnostics": refs,
                }
                results.append(result)
                print(
                    f"[{i}/24] {task['id']} | references {sum(bool(r['selected_ranks']) for r in refs)}/{len(refs)} | eligible {len(catalog)} | rerank {rerank_s:.3f}s",
                    flush=True,
                )
            report = {
                "metadata": {
                    "experiment": "installed_guarded_merge50_to10_replay",
                    "baseline_contexts_sha256": BASE_SHA,
                    "baseline_dataset_sha256": data["metadata"]["dataset_sha256"],
                    "collection": COLLECTION,
                    "corpus_sha256_new_canonical_format": digest(corpus),
                    "stage_sha256": STAGE_SHA,
                    "guard_sha256": GUARD_SHA,
                    "runner_sha256": sha(Path(__file__)),
                    "candidate_depth": 50,
                    "dense_keep": 5,
                    "final_context": 10,
                    "packages": {
                        p: importlib.metadata.version(p)
                        for p in ("qdrant-client", "sentence-transformers", "torch")
                    },
                    "external_llm_calls": 0,
                    "limitations": [
                        "Development replay on previously evaluated synthetic questions; not independent holdout.",
                        "All four synthetic documents allowed; authenticated ACL integration was tested separately.",
                        "Exact reference diagnostics do not establish semantic quality or attack resistance.",
                        "Corpus reconciled against historical frozen top10 and reference matches; new canonical fingerprint is not the older fingerprint algorithm.",
                        "Embedding/reranking measurements exclude Qdrant copy and explicit warmup; local load can vary.",
                    ],
                },
                "summary": summary(results),
                "tasks": results,
            }
            path = save_new(report)
            print(json.dumps(report["summary"], indent=2))
            print("Replay:", path)
            print("Replay SHA-256:", sha(path))
            print("External LLM/judge API calls: 0")
        finally:
            client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    data = load_inputs()
    print(
        "PASS: 24 frozen tasks, 45 references, 38 baseline hits; exact staging/guard hashes.",
        flush=True,
    )
    if args.validate_only:
        print(
            "Validation only: no model imports, vector access, API calls or output writes."
        )
        return
    run(data)


if __name__ == "__main__":
    main()
