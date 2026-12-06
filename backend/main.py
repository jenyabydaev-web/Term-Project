from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from backend.schemas import CommentWebhook, SettingsUpdate
from backend.services.comment_agent import generate_reply
from backend.storage import (
    count_comments_by_status,
    create_comment,
    get_comment,
    get_settings,
    initialize_database,
    list_comments,
    save_settings,
    update_comment,
)

load_dotenv()


logger = logging.getLogger(__name__)


def _provider_error_detail(exc: Exception) -> str:
    """Extract provider error text without logging request data or secrets."""
    body = getattr(exc, "body", None)
    response = getattr(exc, "response", None)
    if body is None and response is not None and hasattr(response, "json"):
        try:
            body = response.json()
        except Exception:
            body = None

    def extract(value: object) -> str | None:
        if isinstance(value, (list, tuple)):
            for item in value:
                detail = extract(item)
                if detail:
                    return detail
            return None
        if isinstance(value, str):
            return " ".join(value.split()) or None
        if not isinstance(value, dict):
            return None

        nested = value.get("error")
        if nested is not None:
            detail = extract(nested)
            if detail:
                return detail

        details = [
            f"{key}: {value[key]}"
            for key in ("code", "status", "message")
            if value.get(key) not in (None, "")
        ]
        return "; ".join(details) or None

    detail = extract(body)
    if detail:
        return detail[:400]

    message = getattr(exc, "message", None)
    if isinstance(message, str) and message.strip():
        return " ".join(message.split())[:400]
    return " ".join(str(exc).split())[:400] or exc.__class__.__name__


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(title="AI & Data Lab API", version="0.2.0", lifespan=lifespan)


def _process_comment(comment_id: str) -> None:
    record = get_comment(comment_id)
    if record is None:
        return
    if not bool(get_settings()["auto_reply_enabled"]):
        return

    update_comment(comment_id, status="processing", error_summary=None)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    try:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured on the API service.")
        reply, policy_reference = generate_reply(
            api_key,
            platform=str(record["platform"]),
            author=str(record["author"]),
            tone=str(record["tone"]),
            comment=str(record["comment_text"]),
            extra_context=str(record["extra_context"]),
        )
        update_comment(
            comment_id,
            status="completed",
            ai_reply=reply,
            policy_reference=policy_reference,
            tool_called=True,
            error_summary=None,
        )
    except Exception as exc:
        summary = _provider_error_detail(exc)
        logger.error("Comment reply generation failed (%s): %s", exc.__class__.__name__, summary)
        update_comment(
            comment_id,
            status="failed",
            error_summary=f"{exc.__class__.__name__}: {summary}",
        )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ai-data-lab-api"}


@app.post("/webhook/comment")
def comment_webhook(
    payload: CommentWebhook,
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    settings = get_settings()
    comment_data = payload.model_dump()
    if comment_data["tone"] is None:
        comment_data["tone"] = settings["default_tone"]
    record, created = create_comment(comment_data)
    if not created:
        return JSONResponse(
            status_code=200,
            content={
                "accepted": True,
                "duplicate": True,
                "comment_id": payload.comment_id,
                "status": record["status"],
                "message": "This comment_id was already received; it was not processed again.",
            },
        )

    if bool(settings["auto_reply_enabled"]):
        background_tasks.add_task(_process_comment, payload.comment_id)
        message = "Comment event accepted; reply generation is queued."
    else:
        message = "Comment saved as pending; automatic reply generation is disabled."
    return JSONResponse(
        status_code=202,
        content={
            "accepted": True,
            "duplicate": False,
            "comment_id": payload.comment_id,
            "status": "pending",
            "message": message,
        },
    )


@app.get("/api/comments")
@app.get("/comments", include_in_schema=False)
def comments(limit: int = Query(default=200, ge=1, le=500)) -> dict[str, object]:
    return {
        "items": [_public_comment(item) for item in list_comments(limit)],
        "counts": count_comments_by_status(),
    }


def _public_comment(record: dict[str, object]) -> dict[str, object]:
    item = dict(record)
    item["content"] = item.pop("comment_text", "")
    return item


@app.get("/api/comments/{comment_id}")
@app.get("/comments/{comment_id}", include_in_schema=False)
def comment_detail(comment_id: str) -> dict[str, object]:
    record = get_comment(comment_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Comment was not found.")
    return _public_comment(record)


@app.get("/api/settings")
@app.get("/settings", include_in_schema=False)
def read_settings() -> dict[str, object]:
    return get_settings()


@app.patch("/api/settings")
@app.put("/settings", include_in_schema=False)
def write_settings(payload: SettingsUpdate) -> dict[str, object]:
    return save_settings(payload.auto_reply_enabled, payload.default_tone)
