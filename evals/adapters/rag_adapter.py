
from financial_rag.llm.gemini import get_gemini_llm
from financial_rag.llm.router import extract_text
from financial_rag.rag.pipeline import (
    build_rag_prompt,
    format_context,
    retrieve_chunks,
)


def run_baseline_for_evaluation(
    question: str,
    top_k: int = 5,
) -> dict:
    """
    Execute Baseline RAG without cache or provider fallback.

    Returns the answer and actual retrieved context
    required by the evaluation framework.
    """

    # 1. Retrieve chunks
    results = retrieve_chunks(
        query=question,
        top_k=top_k,
    )

    # 2. Format context for the existing RAG prompt
    context = format_context(results)

    # 3. Generate answer using a fixed provider
    prompt = build_rag_prompt(
        question=question,
        context=context,
    )

    llm = get_gemini_llm()
    response = llm.invoke(prompt)
    answer = extract_text(response)

    # 4. Preserve the actual retrieved context
    retrieval_context = [
        str(result.payload.get("text", ""))
        for result in results
        if result.payload and result.payload.get("text")
    ]

    # 5. Preserve source metadata for diagnostics
    sources = [
        {
            "document": result.payload.get("document"),
            "section": result.payload.get("section"),
            "chunk_id": result.payload.get("chunk_id"),
        }
        for result in results
        if result.payload
    ]

    return {
        "question": question,
        "answer": answer,
        "retrieval_context": retrieval_context,
        "sources": sources,
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "top_k": top_k,
    }
