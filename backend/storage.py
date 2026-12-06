from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


DEFAULT_TONE = "Дружелюбный"


def _database_path() -> Path:
    configured = os.getenv("DATABASE_PATH", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / "data" / "comments.db"


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 15000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize_database() -> None:
    with _connection() as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS comments (
                comment_id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL,
                platform TEXT NOT NULL,
                author TEXT NOT NULL,
                comment_text TEXT NOT NULL,
                tone TEXT NOT NULL,
                extra_context TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
                ai_reply TEXT,
                policy_reference TEXT,
                tool_called INTEGER NOT NULL DEFAULT 0,
                error_summary TEXT,
                received_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                processing_at TEXT,
                processed_at TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                auto_reply_enabled INTEGER NOT NULL DEFAULT 1,
                default_tone TEXT NOT NULL DEFAULT 'Дружелюбный',
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """INSERT OR IGNORE INTO app_settings
               (singleton_id, auto_reply_enabled, default_tone, updated_at)
               VALUES (1, 1, ?, ?)""",
            (DEFAULT_TONE, _now()),
        )
        existing_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(comments)").fetchall()
        }
        if "processing_at" not in existing_columns:
            connection.execute("ALTER TABLE comments ADD COLUMN processing_at TEXT")
        if "processed_at" not in existing_columns:
            connection.execute("ALTER TABLE comments ADD COLUMN processed_at TEXT")


def create_comment(payload: dict[str, object]) -> tuple[dict[str, object], bool]:
    now = _now()
    with _connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO comments (
                comment_id, post_id, platform, author, comment_text, tone,
                extra_context, status, received_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            ON CONFLICT(comment_id) DO NOTHING
            """,
            (
                payload["comment_id"], payload["post_id"], payload["platform"],
                payload["author"], payload["content"], payload["tone"],
                payload.get("extra_context", ""), now, now,
            ),
        )
        row = connection.execute(
            "SELECT * FROM comments WHERE comment_id = ?", (payload["comment_id"],)
        ).fetchone()
        return dict(row), cursor.rowcount == 1


def get_comment(comment_id: str) -> dict[str, object] | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM comments WHERE comment_id = ?", (comment_id,)
        ).fetchone()
        return dict(row) if row else None


def update_comment(comment_id: str, **updates: object) -> dict[str, object] | None:
    allowed = {
        "status", "ai_reply", "policy_reference", "tool_called", "error_summary",
        "processing_at", "processed_at",
    }
    unknown = set(updates) - allowed
    if unknown:
        raise ValueError(f"Unsupported comment fields: {sorted(unknown)}")
    values = dict(updates)
    if values.get("status") == "processing":
        values.setdefault("processing_at", _now())
    if values.get("status") in {"completed", "failed"}:
        values.setdefault("processed_at", _now())
    if "tool_called" in values:
        values["tool_called"] = int(bool(values["tool_called"]))
    values["updated_at"] = _now()
    assignments = ", ".join(f"{column} = ?" for column in values)
    with _connection() as connection:
        connection.execute(
            f"UPDATE comments SET {assignments} WHERE comment_id = ?",
            (*values.values(), comment_id),
        )
        row = connection.execute(
            "SELECT * FROM comments WHERE comment_id = ?", (comment_id,)
        ).fetchone()
        return dict(row) if row else None


def list_comments(limit: int = 200) -> list[dict[str, object]]:
    safe_limit = max(1, min(int(limit), 500))
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM comments ORDER BY received_at DESC LIMIT ?", (safe_limit,)
        ).fetchall()
        return [dict(row) for row in rows]


def count_comments_by_status() -> dict[str, int]:
    counts = {status: 0 for status in ("pending", "processing", "completed", "failed")}
    with _connection() as connection:
        rows = connection.execute(
            "SELECT status, COUNT(*) AS total FROM comments GROUP BY status"
        ).fetchall()
    counts.update({row["status"]: int(row["total"]) for row in rows})
    counts["total"] = sum(counts.values())
    return counts


def get_settings() -> dict[str, object]:
    with _connection() as connection:
        row = connection.execute(
            "SELECT auto_reply_enabled, default_tone, updated_at FROM app_settings WHERE singleton_id = 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("Application settings have not been initialized.")
        return {
            "auto_reply_enabled": bool(row["auto_reply_enabled"]),
            "default_tone": row["default_tone"],
            "updated_at": row["updated_at"],
        }


def save_settings(auto_reply_enabled: bool, default_tone: str) -> dict[str, object]:
    with _connection() as connection:
        connection.execute(
            """UPDATE app_settings SET auto_reply_enabled = ?, default_tone = ?, updated_at = ?
               WHERE singleton_id = 1""",
            (int(auto_reply_enabled), default_tone, _now()),
        )
    return get_settings()
