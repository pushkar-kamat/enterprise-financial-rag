"""Protected RAG entry point. Do not call the legacy shared-cache pipeline here."""
import os
from fastapi import HTTPException
from qdrant_client.models import Filter, FieldCondition, MatchAny
from backend.document_acl import permitted_document_ids
from financial_rag.embeddings.model import embedding_model
from financial_rag.llm.router import generate_response
from financial_rag.rag.pipeline import build_rag_prompt, format_context
from financial_rag.vectorstore.qdrant import COLLECTION_NAME, qdrant_client

NO_SUPPORT = "I could not find sufficient support for this answer in the provided policies."


def retrieve_authorized(question: str, allowed: set[int], top_k: int = 5):
    if not allowed:
        return []
    vector = embedding_model.encode(question, normalize_embeddings=True).tolist()
    points = qdrant_client.query_points(
        collection_name=COLLECTION_NAME, query=vector, limit=top_k, with_payload=True,
        query_filter=Filter(must=[FieldCondition(
            key="document_id", match=MatchAny(any=sorted(allowed)))]),
    ).points
    # Defense in depth: reject malformed/unexpected results before prompt construction.
    for point in points:
        doc_id = (point.payload or {}).get("document_id")
        if type(doc_id) is not int or doc_id not in allowed:
            raise HTTPException(status_code=503, detail="Authorized retrieval unavailable.")
    return points


def answer_for_user(question, current_user, db, top_k=5):
    mode = os.getenv("FINANCIAL_RAG_GUARDED_MODE", "0")
    if mode == "1":
        from backend.guarded_rag import answer_guarded
        return answer_guarded(
            question, current_user, db, retrieve=retrieve_authorized,
            permitted=permitted_document_ids,
        )
    if mode != "0":
        raise HTTPException(status_code=503, detail="Invalid RAG configuration.")
    allowed = permitted_document_ids(db, current_user.id)
    points = retrieve_authorized(question, allowed, top_k)
    if not points:
        return {"answer": NO_SUPPORT, "provider": "authorization", "sources": "",
                "cached": False, "frequency": 1, "document_ids": []}
    used = {point.payload["document_id"] for point in points}
    if not used.issubset(permitted_document_ids(db, current_user.id)):
        raise HTTPException(status_code=403, detail="Document access changed. Retry the request.")
    context = format_context(points)
    answer, provider = generate_response(build_rag_prompt(question=question, context=context))
    # Recheck prior to storing/returning; this is not an atomic cross-service revocation guarantee.
    if not used.issubset(permitted_document_ids(db, current_user.id)):
        raise HTTPException(status_code=403, detail="Document access changed. Retry the request.")
    sources = list(dict.fromkeys(
        f"{p.payload.get('document')} | {p.payload.get('section')}" for p in points))
    return {"answer": answer, "provider": provider, "sources": "\n".join(sources),
            "cached": False, "frequency": 1, "document_ids": sorted(used)}
