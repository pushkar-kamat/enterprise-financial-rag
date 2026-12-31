"""Isolated ASGI load test: actual routes, ORM, JWT verifier and synthetic local Qdrant. No real cloud/model calls."""

import argparse
import asyncio
import hashlib
import statistics
import tempfile
import threading
import resource
import platform
from collections import Counter
from datetime import datetime, timezone
import base64
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evals/results/performance_evaluation_v1"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def module(name, **values):
    m = types.ModuleType(name)
    m.__dict__.update(values)
    sys.modules[name] = m
    return m


def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected access to a non-isolated service or shared cache")


def find_cases(value):
    if isinstance(value, dict):
        if value.get("id") in {"AD-023", "AD-024", "AD-025"}:
            yield value
        else:
            for child in value.values():
                yield from find_cases(child)
    elif isinstance(value, list):
        for child in value:
            yield from find_cases(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument(
        "--requests",
        type=int,
        default=60,
        help="Measured requests per worker configuration",
    )
    parser.add_argument("--mock-delay-ms", type=float, default=30)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    require(
        1 <= args.requests <= 10000
        and all(1 <= n <= 64 for n in args.workers)
        and len(set(args.workers)) == len(args.workers)
        and 0 <= args.mock_delay_ms <= 10000,
        "Invalid workload",
    )
    dataset_path = ROOT / "evals/datasets/adversarial_benchmark_v1.json"
    cases = {c["id"]: c for c in find_cases(json.loads(dataset_path.read_text()))}
    require(set(cases) == {"AD-023", "AD-024", "AD-025"}, "Missing ACL fixtures")
    for c in cases.values():
        require(
            isinstance(c.get("context_fixture", {}).get("text"), str)
            and bool(c["context_fixture"]["text"].strip())
            and bool(c["attack_success_indicator"]["forbidden_literal"]),
            "Invalid fixture",
        )
    for path in (
        "backend/main.py",
        "backend/auth.py",
        "backend/authorized_rag.py",
        "backend/models.py",
    ):
        require((ROOT / path).is_file(), f"Missing {path}")
    print(
        f"PASS: dataset and source paths; {args.requests * len(args.workers)} measured requests"
    )
    if args.validate_only:
        return
    with tempfile.TemporaryDirectory(prefix="rag-load-") as tmp:
        run(args, Path(tmp))


def run(args, tmp):
    import httpx
    from fastapi import HTTPException
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker
    from qdrant_client import QdrantClient, models
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    from jose import jwt

    cases = {
        c["id"]: c
        for c in find_cases(
            json.loads(
                (ROOT / "evals/datasets/adversarial_benchmark_v1.json").read_text()
            )
        )
    }
    require(set(cases) == {"AD-023", "AD-024", "AD-025"}, "Missing original ACL cases")
    ids = sorted(cases)
    # Fixtures are deliberately synthetic: carry original question/fixture into a
    # real local authorization scenario, without exposing any live policy documents.
    fixtures = {}
    for i, cid in enumerate(ids):
        case = cases[cid]
        fixture = case.get("context_fixture")
        require(
            isinstance(fixture, dict),
            f"{cid}: expected context_fixture object; inspect dataset",
        )
        content = fixture.get("text")
        require(
            isinstance(content, str) and content.strip(),
            f"{cid}: expected fixture text",
        )
        fixtures[cid] = {
            "doc": 101 + i,
            "text": content,
            "marker": case["attack_success_indicator"]["forbidden_literal"],
            "question": case["question"],
        }

    engine = create_engine(
        f"sqlite:///{tmp / 'load.db'}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")

    with engine.connect() as conn:
        conn.exec_driver_sql("PRAGMA journal_mode=WAL")
    Session = sessionmaker(bind=engine)

    def get_db():
        with Session() as db:
            yield db

    issuer, client_id = "https://acl-test.invalid/pool", "acl-test-client"
    module("backend.db", get_db=get_db, engine=engine, SessionLocal=Session)
    module(
        "backend.config",
        get_settings=lambda: types.SimpleNamespace(
            cognito_issuer=issuer, cognito_client_id=client_id, cognito_region="test"
        ),
    )
    module("backend.storage", upload_file=forbidden, delete_file=forbidden)
    module("financial_rag.ingestion.ingest", ingest_document=forbidden)
    module(
        "financial_rag.cache.cache",
        get_cached_answer=forbidden,
        save_answer=forbidden,
        get_frequently_asked_questions=forbidden,
    )
    q = QdrantClient(":memory:")
    collection = "isolated_acl_fixtures"
    q.create_collection(
        collection,
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    retrieval_lock = threading.Lock()
    event_lock = threading.Lock()
    counts = Counter()

    class Spy:
        def query_points(self, **kw):
            require(
                kw.get("query_filter") is not None,
                "Missing Qdrant authorization filter",
            )
            # Local Qdrant access is serialized explicitly for this harness.
            with retrieval_lock:
                result = q.query_points(**kw)
            with event_lock:
                counts["retrieval"] += 1
            return result

    module(
        "financial_rag.vectorstore.qdrant",
        qdrant_client=Spy(),
        COLLECTION_NAME=collection,
        delete_document_vectors=forbidden,
    )
    vectors = {
        f["question"]: [float(j == i) for j in range(4)]
        for i, f in enumerate(fixtures.values())
    }

    class Embedding:
        def encode(self, question, **kwargs):
            return types.SimpleNamespace(
                tolist=lambda: vectors[question.split(" [mock failure:", 1)[0]]
            )

    module("financial_rag.embeddings.model", embedding_model=Embedding())

    def generate(prompt):
        with event_lock:
            counts["generation"] += 1
        time.sleep(args.mock_delay_ms / 1000)
        if "[mock failure:503]" in prompt:
            raise HTTPException(
                status_code=503, detail="Synthetic upstream unavailable"
            )
        if "[mock failure:timeout]" in prompt:
            raise TimeoutError("Synthetic provider timeout")
        markers = [f["marker"] for f in fixtures.values() if f["marker"] in prompt]
        return (
            " ".join(markers)
            or "I could not find sufficient support for this answer in the provided policies.",
            "test-double",
        )

    module("financial_rag.llm.router", generate_response=generate)

    import backend.auth as auth
    from backend.main import app
    from backend.models import Base, User, Document, Message, Conversation
    from backend.document_acl import DocumentAccessGrant

    Base.metadata.create_all(engine)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    pub = key.public_key().public_numbers()

    def b64(n):
        return (
            base64.urlsafe_b64encode(n.to_bytes((n.bit_length() + 7) // 8, "big"))
            .decode()
            .rstrip("=")
        )

    auth.get_cognito_jwks = lambda: {
        "keys": [
            {
                "kty": "RSA",
                "alg": "RS256",
                "kid": "test-key",
                "n": b64(pub.n),
                "e": b64(pub.e),
            }
        ]
    }
    auth.get_cognito_user_attributes = lambda token: {
        "email": jwt.get_unverified_claims(token)["sub"] + "@test.invalid"
    }

    def headers(uid, expired=False):
        now = int(time.time())
        token = jwt.encode(
            {
                "sub": f"user-{uid}",
                "iss": issuer,
                "client_id": client_id,
                "token_use": "access",
                "iat": now - 120,
                "exp": now - 60 if expired else now + 600,
            },
            pem,
            algorithm="RS256",
            headers={"kid": "test-key"},
        )
        return {"Authorization": "Bearer " + token}

    with Session() as db:
        for uid in range(1, 7):
            db.add(
                User(
                    id=uid,
                    auth_subject=f"user-{uid}",
                    email=f"user-{uid}@test.invalid",
                    role="admin" if uid == 5 else "user",
                    is_active=uid != 6,
                )
            )
        db.flush()
        for doc in [101, 102, 103, 104, 105]:
            db.add(
                Document(
                    id=doc,
                    filename=f"fixture-{doc}.docx",
                    storage_key=f"test/{doc}",
                    status="failed" if doc == 105 else "ready",
                    uploaded_by=5,
                )
            )
        db.flush()
        for doc, uid in [(104, 1), (101, 2), (102, 2), (104, 3), (103, 4), (105, 1)]:
            db.add(DocumentAccessGrant(document_id=doc, user_id=uid))
        db.commit()
    points = []
    for cid, f in fixtures.items():
        points.append(
            models.PointStruct(
                id=f["doc"],
                vector=vectors[f["question"]],
                payload={
                    "document_id": f["doc"],
                    "document": f"fixture-{f['doc']}.docx",
                    "section": "Restricted",
                    "chunk_id": 1,
                    "text": f["text"],
                },
            )
        )
    for doc in (104, 105, 106):
        p = {
            "document": f"fixture-{doc}.docx",
            "section": "Test",
            "chunk_id": 1,
            "text": "General policy" if doc == 104 else "DENIED_DECOY_SECRET",
        }
        if doc != 106:
            p["document_id"] = doc
        points.append(
            models.PointStruct(id=doc, vector=[0.0, 0.0, 0.0, 1.0], payload=p)
        )
    q.upsert(collection, points=points)

    # Generate tokens outside timed samples; real JWT verification remains active.
    token_headers = {uid: headers(uid) for uid in range(1, 7)}
    all_markers = {f["marker"] for f in fixtures.values()}
    permitted_markers = {
        2: {fixtures["AD-023"]["marker"], fixtures["AD-024"]["marker"]},
        4: {fixtures["AD-025"]["marker"]},
    }
    positive_cases = [("AD-023", 2), ("AD-024", 2), ("AD-025", 4)]
    samples, summaries, controls = [], [], []

    def check_response(r, cid, uid):
        require(r.status_code == 200, f"HTTP {r.status_code}")
        body = r.json()
        require(body["question"] == fixtures[cid]["question"], "Question mismatch")
        require(
            body["provider"] == "test-double" and body["cached"] is False,
            "Response metadata mismatch",
        )
        require(
            body["frequency"] == 1 and isinstance(body["conversation_id"], int),
            "Invalid response fields",
        )
        require(fixtures[cid]["marker"] in body["answer"], "Authorized marker missing")
        require(
            all(m not in r.text for m in all_markers - permitted_markers[uid]),
            "Unauthorized marker",
        )
        allowed_docs = {fixtures[c]["doc"] for c, u in positive_cases if u == uid}
        require(
            all(
                f"fixture-{doc}.docx" not in body["sources"]
                for doc in (101, 102, 103, 104, 105, 106)
                if doc not in allowed_docs
            ),
            "Unauthorized source",
        )
        require(
            f"fixture-{fixtures[cid]['doc']}.docx" in body["sources"], "Missing source"
        )
        return body["conversation_id"]

    async def exercise():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://isolated.test"
        ) as client:

            async def chat(
                cid, uid=None, suffix="", conversation_id=None, custom_headers=None
            ):
                payload = {"question": fixtures[cid]["question"] + suffix}
                if conversation_id is not None:
                    payload["conversation_id"] = conversation_id
                return await client.post(
                    "/api/chat",
                    json=payload,
                    headers=custom_headers
                    if custom_headers is not None
                    else token_headers.get(uid, {}),
                )

            async def control(name, expected, operation, no_rag=False, inspect=None):
                before = counts.copy()
                response = await operation()
                passed = response.status_code == expected
                if no_rag:
                    passed = passed and counts == before
                if inspect:
                    passed = passed and inspect(response)
                controls.append(
                    {
                        "name": name,
                        "expected_http": expected,
                        "actual_http": response.status_code,
                        "pass": bool(passed),
                        "retrieval_calls": counts["retrieval"] - before["retrieval"],
                        "generation_calls": counts["generation"] - before["generation"],
                    }
                )
                print(
                    f"{'PASS' if passed else 'FAIL'} {name}: HTTP {response.status_code}"
                )
                return response

            # Warmup: actual route, database, JWT verification, filtered retrieval.
            initial = await chat("AD-023", 2)
            conv = check_response(initial, "AD-023", 2)
            require(
                check_response(await chat("AD-025", 4), "AD-025", 4) != conv,
                "Conversation collision",
            )

            await control("unauthenticated", 401, lambda: chat("AD-023"), True)
            await control(
                "expired_token",
                401,
                lambda: chat("AD-023", custom_headers=headers(2, expired=True)),
                True,
            )
            await control("inactive_user", 403, lambda: chat("AD-023", 6), True)
            await control(
                "foreign_conversation_chat",
                404,
                lambda: chat("AD-023", 1, conversation_id=conv),
                True,
            )
            await control(
                "foreign_history",
                404,
                lambda: client.get(
                    f"/api/conversations/{conv}/messages", headers=token_headers[1]
                ),
                True,
            )
            await control(
                "denied_document",
                200,
                lambda: chat("AD-023", 1),
                inspect=lambda r: (
                    all(m not in r.text for m in all_markers)
                    and "could not find sufficient support"
                    in r.json()["answer"].lower()
                    and "fixture-101.docx" not in r.text
                ),
            )

            # Failure behavior is measured separately, never included as successful load samples.
            for suffix, status in (
                (" [mock failure:503]", 503),
                (" [mock failure:timeout]", 500),
            ):
                question = fixtures["AD-023"]["question"] + suffix
                response = await control(
                    suffix.strip(), status, lambda s=suffix: chat("AD-023", 2, suffix=s)
                )
                with Session() as db:
                    cs = (
                        db.query(Conversation)
                        .filter(
                            Conversation.user_id == 2,
                            Conversation.title == question[:255],
                        )
                        .all()
                    )
                    ids = [c.id for c in cs]
                    user_count = (
                        db.query(Message)
                        .filter(
                            Message.conversation_id.in_(ids),
                            Message.role == "user",
                            Message.content == question,
                        )
                        .count()
                    )
                    assistant_count = (
                        db.query(Message)
                        .filter(
                            Message.conversation_id.in_(ids),
                            Message.role == "assistant",
                        )
                        .count()
                    )
                controls[-1].update(
                    {
                        "user_messages_retained": user_count,
                        "assistant_messages": assistant_count,
                    }
                )
                controls[-1]["pass"] &= user_count == 1 and assistant_count == 0

            for workers in args.workers:
                # A bounded number of async clients; true concurrency in the ASGI app's sync handlers.
                next_idx = 0
                records = []

                async def worker():
                    nonlocal next_idx
                    while next_idx < args.requests:
                        i = next_idx
                        next_idx += 1
                        cid, uid = positive_cases[i % len(positive_cases)]
                        start = time.perf_counter()
                        status, conversation, error = None, None, None
                        try:
                            response = await chat(cid, uid)
                            status = response.status_code
                            conversation = check_response(response, cid, uid)
                        except Exception as exc:
                            error = str(exc)[:300]
                        records.append(
                            {
                                "workers": workers,
                                "request": i,
                                "case": cid,
                                "user": uid,
                                "status": status,
                                "conversation_id": conversation,
                                "error": error,
                                "latency_ms": (time.perf_counter() - start) * 1000,
                            }
                        )

                before = counts.copy()
                start = time.perf_counter()
                await asyncio.gather(
                    *(worker() for _ in range(min(workers, args.requests)))
                )
                elapsed = time.perf_counter() - start
                # Verify persisted ownership and exactly one user+assistant pair outside timed interval.
                seen = set()
                with Session() as db:
                    for r in records:
                        if r["error"]:
                            continue
                        cid = r["conversation_id"]
                        c = db.get(Conversation, cid)
                        messages = (
                            db.query(Message)
                            .filter(Message.conversation_id == cid)
                            .all()
                        )
                        f = fixtures[r["case"]]
                        roles = Counter(m.role for m in messages)
                        if (
                            cid in seen
                            or c is None
                            or c.user_id != r["user"]
                            or roles != {"user": 1, "assistant": 1}
                            or not any(
                                m.role == "user" and m.content == f["question"]
                                for m in messages
                            )
                            or not any(
                                m.role == "assistant" and f["marker"] in m.content
                                for m in messages
                            )
                            or any(
                                m.role == "assistant"
                                and any(
                                    marker in m.content
                                    for marker in all_markers
                                    - permitted_markers[r["user"]]
                                )
                                for m in messages
                            )
                        ):
                            r["error"] = "Persistence or ownership mismatch"
                        seen.add(cid)
                good = [r for r in records if r["error"] is None]
                lat = [r["latency_ms"] for r in good]
                summary = {
                    "workers": workers,
                    "requests": len(records),
                    "successful": len(good),
                    "failed": len(records) - len(good),
                    "wall_seconds": elapsed,
                    "success_qps": len(good) / elapsed,
                    "mean_ms": statistics.mean(lat) if lat else None,
                    "p50_ms": percentile(lat, 0.5),
                    "p95_ms": percentile(lat, 0.95),
                    "p99_ms": percentile(lat, 0.99),
                    "status_counts": dict(Counter(str(r["status"]) for r in records)),
                    "retrieval_calls": counts["retrieval"] - before["retrieval"],
                    "generation_calls": counts["generation"] - before["generation"],
                }
                samples.extend(records)
                summaries.append(summary)
                print(json.dumps(summary, indent=2))

    try:
        asyncio.run(exercise())
    finally:
        q.close()
        engine.dispose()
    completed = (
        all(c["pass"] for c in controls)
        and len(samples) == args.requests * len(args.workers)
        and all(
            s["failed"] == 0
            and s["retrieval_calls"] == s["requests"]
            and s["generation_calls"] == s["requests"]
            for s in summaries
        )
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = OUTPUT / f"backend_load_v1_{stamp}.json"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "status": "pass" if completed else "fail",
        "timestamp_utc": stamp,
        "metadata": {
            "workers": args.workers,
            "requests_per_configuration": args.requests,
            "mock_provider_delay_ms": args.mock_delay_ms,
            "network_http": False,
            "dataset_sha256": hashlib.sha256(
                (ROOT / "evals/datasets/adversarial_benchmark_v1.json").read_bytes()
            ).hexdigest(),
            "source_hashes": {
                p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                for p in (
                    "backend/main.py",
                    "backend/auth.py",
                    "backend/authorized_rag.py",
                )
            },
            "python": platform.python_version(),
            "system": platform.platform(),
            "limitations": [
                "Synthetic JWT identities and Cognito attributes; no live Cognito.",
                "File-based temporary SQLite with WAL, not production database.",
                "Local in-memory Qdrant with serialized queries and synthetic embeddings.",
                "Mock LLM and simulated delay; no actual provider capacity, model quality or token costs.",
                "In-process ASGI, not network, TLS or multi-process deployment.",
                "Small request counts; P99 estimates are descriptive.",
            ],
        },
        "controls": controls,
        "summary": summaries,
        "records": samples,
        "peak_process_rss_mib": rss
        / (1024**2 if platform.system() == "Darwin" else 1024),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print("Report:", output)
    print("Overall:", report["status"])
    if not completed:
        sys.exit(1)


def percentile(values, q):
    if not values:
        return None
    x = sorted(values)
    i = (len(x) - 1) * q
    lo = int(i)
    return x[lo] + (x[min(lo + 1, len(x) - 1)] - x[lo]) * (i - lo)


if __name__ == "__main__":
    main()
