from __future__ import annotations

from google import genai
from google.genai import types


GENERATION_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash")
EMBEDDING_MODEL = "gemini-embedding-001"


def _is_unavailable(exc: Exception) -> bool:
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return status == 503 or str(status) == "503" or "503 UNAVAILABLE" in str(exc)


def generate_text(api_key: str, prompt: str) -> str:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    for index, model in enumerate(GENERATION_MODELS):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            answer = (response.text or "").strip()
            if not answer:
                raise RuntimeError("Gemini returned an empty response.")
            return answer
        except Exception as exc:
            if index == 0 and _is_unavailable(exc):
                continue
            raise
    raise RuntimeError("Gemini models are temporarily unavailable. Please try again shortly.")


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
