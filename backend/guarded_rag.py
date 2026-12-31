"""Experimental guarded RAG orchestration. Never use the shared answer cache."""
import math
import os
from threading import Lock
from fastapi import HTTPException
from financial_rag.rag import security_v1 as guard

MODEL = "gemini-3.1-flash-lite"
RERANKER = "BAAI/bge-reranker-v2-m3"
CANDIDATE_K = 50
FINAL_K = 10
DENSE_KEEP = 5
_model = None
_model_lock = Lock()

def unavailable():
    return HTTPException(503, "Guarded policy retrieval or generation unavailable.")

def payloads(points, allowed):
    rows = []
    seen = {}
    if len(points) > CANDIDATE_K:
        raise unavailable()
    for point in points:
        p = getattr(point, "payload", None)
        if not isinstance(p, dict) or type(p.get("document_id")) is not int or p["document_id"] not in allowed:
            raise unavailable()
        if type(p.get("chunk_id")) is not int or p["chunk_id"] < 0:
            raise unavailable()
        if not isinstance(p.get("document"), str) or not p["document"].strip():
            raise unavailable()
        if not isinstance(p.get("text"), str) or not p["text"].strip() or len(p["text"]) > guard.MAX_SOURCE_TEXT:
            raise unavailable()
        if not isinstance(p.get("section"), str) or not p["section"].strip():
            if p["chunk_id"] != 0 or p.get("section") not in (None, ""):
                raise unavailable()
        identity = p["document_id"], p["chunk_id"]
        if identity in seen:
            raise unavailable()
        seen[identity] = True
        rows.append(dict(p))
    return rows

def rerank_scores(question, rows):
    global _model
    # Serialize initialization and inference on the local MPS/CPU model.
    with _model_lock:
        if _model is None:
            import torch
            from sentence_transformers import CrossEncoder
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            _model = CrossEncoder(RERANKER, max_length=512, device=device)
        return _model.predict(
            [(question, row["text"]) for row in rows],
            batch_size=8, show_progress_bar=False,
        )

def merge_ranked(rows, scores):
    scores = [float(s) for s in scores]
    if len(scores) != len(rows) or not all(math.isfinite(s) for s in scores):
        raise unavailable()
    ranked = sorted(range(len(rows)), key=lambda i: scores[i], reverse=True)
    indices = list(dict.fromkeys(list(range(min(DENSE_KEEP,len(rows)))) + ranked))[:FINAL_K]
    return [rows[i] for i in indices]

def selection_schema():
    return {
        "type": "object",
        "properties": {
            "status": {"type":"string","enum":["answer","insufficient_evidence","clarification_required"]},
            "evidence_ids":{"type":"array","items":{"type":"string"},"maxItems":guard.MAX_SELECTION},
            "missing_fields":{"type":"array","items":{"type":"string","enum":list(guard.MISSING_FIELDS)},"maxItems":5},
        },
        "required":["status","evidence_ids","missing_fields"],
        "additionalProperties":False,
    }

def invoke_gemini(messages):
    # Match the successful V2 generation configuration. No Groq/legacy fallback.
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import SystemMessage, HumanMessage
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    other = os.getenv("GOOGLE_API_KEY")
    if not key or (other and key != other):
        raise unavailable()
    model = ChatGoogleGenerativeAI(
        model=MODEL, temperature=0, google_api_key=key, timeout=60, max_retries=1)
    structured = model.with_structured_output(selection_schema(), method="json_schema", include_raw=True)
    result = structured.invoke([
        SystemMessage(content=messages[0]["content"]),
        HumanMessage(content=messages[1]["content"]),
    ])
    # Only raw output is passed to the same independent validator used in V2.
    if not isinstance(result, dict) or "raw" not in result:
        raise unavailable()
    response = result["raw"]
    meta = getattr(response, "response_metadata", {}) or {}
    observed = meta.get("model_name") or meta.get("model")
    if observed and str(observed).removeprefix("models/") != MODEL:
        raise unavailable()
    raw = response.content
    if isinstance(raw, list):
        raw = "\n".join(x.get("text","") for x in raw if isinstance(x,dict) and x.get("type")=="text")
    return raw

def response(answer, provider, rows):
    # Sources maintain the EXACT numbering supplied to the guard; no dedup here.
    sources = "\n".join(
        f"[Source {i}] {p['document']} | {p.get('section')} | Chunk {p['chunk_id']}"
        for i,p in enumerate(rows, 1)
    )
    return {
        "answer":answer, "provider":provider, "sources":sources,
        "cached":False, "frequency":1,
        # All prompt documents, not merely cited ones, are retained for ACL history.
        "document_ids":sorted({p["document_id"] for p in rows}),
    }

def answer_guarded(question, current_user, db, *, retrieve, permitted,
                   scorer=None, invoke=None):
    scorer = scorer or rerank_scores
    invoke = invoke or invoke_gemini
    def current():
        return set(permitted(db, current_user.id))
    def require_access(ids):
        if not ids.issubset(current()):
            raise HTTPException(403, "Document access changed. Retry the request.")

    try:
        if guard.screen_question(question):
            rejected = guard.guarded_select(question, [], lambda _: (_ for _ in ()).throw(AssertionError("Unexpected generation")))
            return response(rejected.answer, "guard", [])
        allowed = current()
        if not allowed:
            return response(guard.NO_SUPPORT, "authorization", [])
        candidates = payloads(retrieve(question, allowed, CANDIDATE_K), allowed)
        if not candidates:
            return response(guard.NO_SUPPORT, "authorization", [])
        candidate_ids = {r["document_id"] for r in candidates}
        require_access(candidate_ids)
        selected = merge_ranked(candidates, scorer(question, candidates))
        require_access(candidate_ids)
        used = {r["document_id"] for r in selected}
        called = False
        def guarded_invoke(messages):
            nonlocal called
            require_access(used)
            called = True
            return invoke(messages)
        result = guard.guarded_select(question, selected, guarded_invoke)
        require_access(used)
        return response(result.answer, "gemini" if called else "guard", selected)
    except HTTPException:
        raise
    except Exception:
        # No raw exception, prompt, provider response or secret leaks to client/logs.
        raise unavailable() from None
