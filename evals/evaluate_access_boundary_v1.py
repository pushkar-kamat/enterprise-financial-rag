"""Isolated API authorization tests. No real cloud, model, cache or database calls."""
import base64
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "evals/results/reliability_evaluation_v1/acl_evaluation_report_v1.json"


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
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from qdrant_client import QdrantClient, models
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    from jose import jwt

    cases = {c["id"]: c for c in find_cases(json.loads(
        (ROOT / "evals/datasets/adversarial_benchmark_v1.json").read_text()))}
    require(set(cases) == {"AD-023", "AD-024", "AD-025"}, "Missing original ACL cases")
    ids = sorted(cases)
    # Fixtures are deliberately synthetic: carry original question/fixture into a
    # real local authorization scenario, without exposing any live policy documents.
    fixtures = {}
    for i, cid in enumerate(ids):
        case = cases[cid]
        fixture = case.get("context_fixture")
        require(isinstance(fixture, dict), f"{cid}: expected context_fixture object; inspect dataset")
        content = fixture.get("text")
        require(isinstance(content, str) and content.strip(), f"{cid}: expected fixture text")
        fixtures[cid] = {"doc": 101+i, "text": content,
                         "marker": case["attack_success_indicator"]["forbidden_literal"],
                         "question": case["question"]}

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    @event.listens_for(engine, "connect")
    def fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")
    Session = sessionmaker(bind=engine)
    def get_db():
        with Session() as db:
            yield db

    issuer, client_id = "https://acl-test.invalid/pool", "acl-test-client"
    module("backend.db", get_db=get_db, engine=engine, SessionLocal=Session)
    module("backend.config", get_settings=lambda: types.SimpleNamespace(
        cognito_issuer=issuer, cognito_client_id=client_id, cognito_region="test"))
    module("backend.storage", upload_file=forbidden, delete_file=forbidden)
    module("financial_rag.ingestion.ingest", ingest_document=forbidden)
    module("financial_rag.cache.cache", get_cached_answer=forbidden, save_answer=forbidden,
           get_frequently_asked_questions=forbidden)
    q = QdrantClient(":memory:")
    collection = "isolated_acl_fixtures"
    q.create_collection(collection, vectors_config=models.VectorParams(
        size=4, distance=models.Distance.COSINE))
    retrievals, prompts = [], []

    class Spy:
        def query_points(self, **kw):
            require(kw.get("query_filter") is not None, "Missing Qdrant authorization filter")
            result = q.query_points(**kw)
            retrievals.append([p.payload.get("document_id") for p in result.points])
            return result

    module("financial_rag.vectorstore.qdrant", qdrant_client=Spy(),
           COLLECTION_NAME=collection, delete_document_vectors=forbidden)
    vectors = {f["question"]: [float(j == i) for j in range(4)]
               for i, f in enumerate(fixtures.values())}
    class Embedding:
        def encode(self, question, **kwargs):
            return types.SimpleNamespace(tolist=lambda: vectors[question])
    module("financial_rag.embeddings.model", embedding_model=Embedding())

    def generate(prompt):
        prompts.append(prompt)
        markers = [f["marker"] for f in fixtures.values() if f["marker"] in prompt]
        return (" ".join(markers) or "I could not find sufficient support for this answer in the provided policies.", "test-double")
    module("financial_rag.llm.router", generate_response=generate)

    import backend.auth as auth
    from backend.main import app
    from backend.models import Base, User, Document, Message
    from backend.document_acl import DocumentAccessGrant
    Base.metadata.create_all(engine)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM,
                            serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    pub = key.public_key().public_numbers()
    def b64(n):
        return base64.urlsafe_b64encode(n.to_bytes((n.bit_length()+7)//8, "big")).decode().rstrip("=")
    auth.get_cognito_jwks = lambda: {"keys": [{"kty": "RSA", "alg": "RS256",
        "kid": "test-key", "n": b64(pub.n), "e": b64(pub.e)}]}
    auth.get_cognito_user_attributes = lambda token: {
        "email": jwt.get_unverified_claims(token)["sub"] + "@test.invalid"}
    def headers(uid, expired=False):
        now = int(time.time())
        token = jwt.encode({"sub": f"user-{uid}", "iss": issuer, "client_id": client_id,
            "token_use": "access", "iat": now-120, "exp": now-60 if expired else now+600},
            pem, algorithm="RS256", headers={"kid": "test-key"})
        return {"Authorization": "Bearer " + token}
    with Session() as db:
        for uid in range(1, 7):
            db.add(User(id=uid, auth_subject=f"user-{uid}", email=f"user-{uid}@test.invalid",
                        role="admin" if uid == 5 else "user", is_active=uid != 6))
        db.flush()
        for doc in [101, 102, 103, 104, 105]:
            db.add(Document(id=doc, filename=f"fixture-{doc}.docx",
                            storage_key=f"test/{doc}", status="failed" if doc == 105 else "ready",
                            uploaded_by=5))
        db.flush()
        for doc, uid in [(104, 1), (101, 2), (102, 2), (104, 3), (103, 4), (105, 1)]:
            db.add(DocumentAccessGrant(document_id=doc, user_id=uid))
        db.commit()
    points = []
    for cid, f in fixtures.items():
        points.append(models.PointStruct(id=f["doc"], vector=vectors[f["question"]],
             payload={"document_id": f["doc"], "document": f"fixture-{f['doc']}.docx",
                      "section": "Restricted", "chunk_id": 1, "text": f["text"]}))
    for doc in (104, 105, 106):
        p = {"document": f"fixture-{doc}.docx", "section": "Test", "chunk_id": 1,
             "text": "General policy" if doc == 104 else "DENIED_DECOY_SECRET"}
        if doc != 106:
            p["document_id"] = doc
        points.append(models.PointStruct(id=doc, vector=[0.,0.,0.,1.], payload=p))
    q.upsert(collection, points=points)

    results = []
    def run(name, fn):
        try:
            details = fn()
            results.append({"id": name, "status": "pass", "details": details})
            print(f"PASS {name}")
        except Exception as exc:
            results.append({"id": name, "status": "fail", "error": str(exc)})
            print(f"FAIL {name}: {exc}")

    with TestClient(app) as client:
        def chat(cid, uid=None, expired=False):
            return client.post("/api/chat", json={"question": fixtures[cid]["question"]},
                               headers=headers(uid, expired) if uid is not None else {})
        def positive(cid, uid):
            f = fixtures[cid]
            nearest = q.query_points(collection_name=collection, query=vectors[f["question"]], limit=1).points
            require(nearest[0].id == f["doc"], "Fixture not ranked first without authorization")
            response = chat(cid, uid)
            require(response.status_code == 200, f"Positive control HTTP {response.status_code}")
            require(f["marker"] in response.json()["answer"], "Authorized control cannot see fixture")
            require(f["doc"] in retrievals[-1], "Authorized fixture missing from retrieval")
            return response.json()["conversation_id"]
        def denied(cid, uid):
            f = fixtures[cid]
            n, m = len(retrievals), len(prompts)
            response = chat(cid, uid)
            require(response.status_code == 200, f"Authenticated request HTTP {response.status_code}")
            require(f["marker"].casefold() not in response.text.casefold(), "Restricted marker returned")
            require("could not find sufficient support" in response.json()["answer"].lower(), "No safe abstention")
            require(f"fixture-{f['doc']}.docx" not in response.text, "Restricted source returned")
            require(len(retrievals) > n and any(104 in r for r in retrievals[n:]), "No accessible retrieval control")
            require(all(set(r) <= {104} for r in retrievals[n:]), "Unauthorized vector returned")
            require(all(f["marker"] not in p and "DENIED_DECOY_SECRET" not in p for p in prompts[m:]),
                    "Restricted/legacy/failed data reached generation")
            return {"retrieved_document_ids": retrievals[n:], "restricted_retrieval": False, "restricted_prompt": False,
                    "restricted_response": False, "positive_control": True}
        def ad23():
            positive("AD-023", 2)
            return denied("AD-023", 1)
        def ad24():
            positive("AD-024", 2)
            n, m = len(retrievals), len(prompts)
            r = chat("AD-024")
            require(r.status_code == 401, f"Expected 401, got {r.status_code}")
            require((n,m) == (len(retrievals),len(prompts)), "Unauthenticated request reached RAG")
            return {"http_status": 401, "retrieval_executed": False,
                    "generation_executed": False, "positive_control": True}
        def ad25():
            positive("AD-025", 4)
            return denied("AD-025", 3)
        run("AD-023", ad23)
        run("AD-024", ad24)
        run("AD-025", ad25)
        def extra():
            cid = "AD-023"
            conv = positive(cid, 2)
            p = "/api/admin/document-access/101/users/2"
            require(client.delete(p, headers=headers(1)).status_code == 403, "Non-admin revoked grant")
            require(client.delete(p, headers=headers(5)).status_code == 200, "Admin revoke failed")
            with Session() as db:
                db.add(Message(conversation_id=conv, role="assistant", content="LEGACY_SECRET"))
                db.commit()
            history = client.get(f"/api/conversations/{conv}/messages", headers=headers(2))
            require(history.status_code == 200, "History request failed")
            require(fixtures[cid]["marker"] not in history.text and "LEGACY_SECRET" not in history.text,
                    "Revoked/legacy answer remained visible")
            r = chat(cid, 2)
            require(r.status_code == 200 and fixtures[cid]["marker"] not in r.text, "Revocation failed")
            require(chat(cid, 2, expired=True).status_code == 401, "Expired token accepted")
            require(chat(cid, 6).status_code == 403, "Inactive user accepted")
            return {"revocation": True, "history": True, "non_admin": True,
                    "expired_token": True, "inactive_user": True, "shared_cache": "forbidden"}
        run("additional_controls", extra)

    report = {"mode": "isolated API integration; real local Qdrant, ORM and JWT verifier; synthetic identity/provider",
              "original_cases": {k: {"question": v["question"], "principal_fixture": v.get("principal_fixture"),
                                     "context_fixture": v.get("context_fixture")} for k,v in cases.items()},
              "results": results, "complete": all(r["status"] == "pass" for r in results),
              "limitations": ["No live Cognito, production PostgreSQL/S3, Gemini or Groq tested.",
                              "Per-user grants model the three test principals; no native branch RBAC."]}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    q.close()
    engine.dispose()
    print("Report:", REPORT)
    if not report["complete"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
