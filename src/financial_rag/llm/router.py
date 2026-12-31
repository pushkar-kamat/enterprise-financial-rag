from google.api_core.exceptions import GoogleAPIError
from uuid import uuid4
from financial_rag.llm.usage import observed_invoke

from financial_rag.llm.gemini import get_gemini_llm
from financial_rag.llm.groq import get_groq_llm


def extract_text(response) -> str:
    """Extract plain text from a LangChain model response."""

    if isinstance(response.content, str):
        return response.content

    if isinstance(response.content, list):
        text_parts = []

        for item in response.content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))

        return "\n".join(text_parts)

    return str(response.content)


def generate_response(prompt: str) -> tuple[str, str]:
    """
    Generate a response using Gemini first.
    Fall back to Groq if Gemini fails.

    Returns:
        tuple[str, str]: (response_text, provider)
    """

    request_id = str(uuid4())
    try:
        response = observed_invoke(
            get_gemini_llm, prompt, provider="gemini",
            model="gemini-3.1-flash-lite", request_id=request_id
        )

        return extract_text(response), "gemini"

    except (GoogleAPIError, TimeoutError, ConnectionError) as gemini_error:
        print(f"Gemini failed: {gemini_error}")
        print("Falling back to Groq...")

        response = observed_invoke(
            get_groq_llm, prompt, provider="groq",
            model="openai/gpt-oss-120b", request_id=request_id, attempt=2
        )

        return extract_text(response), "groq"