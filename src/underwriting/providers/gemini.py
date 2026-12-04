"""Create the shared LangChain Gemini client for a pipeline run."""

import os

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from underwriting.providers.settings import model_name, timeout_seconds


def create_chat_model() -> ChatGoogleGenerativeAI:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is required")
    return ChatGoogleGenerativeAI(
        model=model_name("GEMINI_MODEL"),
        api_key=key,
        timeout=timeout_seconds("gemini"),
        max_retries=1,
        max_tokens=8192,
        thinking_level="low",
    )


def create_policy_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Embed policy passages and questions through the Gemini Developer API."""
    return GoogleGenerativeAIEmbeddings(
        model=model_name("GEMINI_EMBEDDING_MODEL"),
        vertexai=False,
    )
