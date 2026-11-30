from __future__ import annotations

from google import genai
from google.genai import types


GENERATION_MODEL = "gemini-3.8-flash"
EMBEDDING_MODEL = "gemini-embedding-001"


def generate_text(api_key: str, prompt: str) -> str:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    response = client.models.generate_content(model=GENERATION_MODEL, contents=prompt)
    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")
    return answer


def embed_texts(api_key: str, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    response = client.models.embed_content(model=EMBEDDING_MODEL, contents=texts)
    return [list(item.values) for item in (response.embeddings or [])]
