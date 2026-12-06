from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "comments.db"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with TestClient(app) as test_client:
        yield test_client


def _event(comment_id: str = "cmt-test-1", **updates) -> dict[str, object]:
    payload: dict[str, object] = {
        "comment_id": comment_id,
        "post_id": "post-213",
        "author": "user_01",
        "content": "Спасибо за информацию!",
        "platform": "test",
    }
    payload.update(updates)
    return payload


def test_valid_webhook_saves_and_completes_comment(client, monkeypatch):
    statuses: list[str] = []
    update = main.update_comment

    def record_status(comment_id: str, **fields):
        if "status" in fields:
            statuses.append(str(fields["status"]))
        return update(comment_id, **fields)

    monkeypatch.setattr(main, "update_comment", record_status)
    monkeypatch.setattr(main, "generate_reply", lambda *_args, **_kwargs: ("Рады помочь!", "general guidance"))

    response = client.post("/webhook/comment", json=_event())

    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    detail = client.get("/api/comments/cmt-test-1").json()
    assert detail["content"] == "Спасибо за информацию!"
    assert detail["ai_reply"] == "Рады помочь!"
    assert detail["status"] == "completed"
    assert detail["tool_called"] == 1
    assert statuses == ["processing", "completed"]


def test_missing_required_content_returns_422(client):
    payload = _event()
    payload.pop("content")

    response = client.post("/webhook/comment", json=payload)

    assert response.status_code == 422
    assert client.get("/api/comments").json()["counts"]["total"] == 0


def test_duplicate_comment_id_is_not_processed_twice(client, monkeypatch):
    calls = []

    def fake_reply(*_args, **_kwargs):
        calls.append(True)
        return "Ответ", "guidance"

    monkeypatch.setattr(main, "generate_reply", fake_reply)
    first = client.post("/webhook/comment", json=_event("cmt-duplicate"))
    second = client.post("/webhook/comment", json=_event("cmt-duplicate", content="Повторная доставка"))

    assert first.status_code == 202
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert len(calls) == 1
    assert client.get("/api/comments").json()["counts"]["total"] == 1


def test_disabled_auto_reply_keeps_comment_pending(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "generate_reply", lambda *_args, **_kwargs: calls.append(True))

    setting_response = client.patch(
        "/api/settings",
        json={"auto_reply_enabled": False, "default_tone": "Краткий"},
    )
    webhook_response = client.post("/webhook/comment", json=_event("cmt-disabled"))

    assert setting_response.status_code == 200
    assert setting_response.json()["default_tone"] == "Краткий"
    assert webhook_response.status_code == 202
    detail = client.get("/api/comments/cmt-disabled").json()
    assert detail["status"] == "pending"
    assert detail["tone"] == "Краткий"
    assert calls == []


def test_provider_failure_is_saved_as_failed(client, monkeypatch):
    def fail_reply(*_args, **_kwargs):
        raise RuntimeError("temporary Gemini failure")

    monkeypatch.setattr(main, "generate_reply", fail_reply)
    response = client.post("/webhook/comment", json=_event("cmt-failed"))
    detail = client.get("/api/comments/cmt-failed").json()

    assert response.status_code == 202
    assert detail["status"] == "failed"
    assert "temporary Gemini failure" in detail["error_summary"]


def test_custom_tool_is_registered_and_its_result_is_used(monkeypatch):
    from backend.services import comment_agent

    tool_calls = []
    executor_inputs = []
    registered_tools = []
    original_tool = comment_agent.lookup_reply_guidance

    class ToolProbe:
        def invoke(self, payload):
            tool_calls.append(payload)
            return "Refund policy guidance: do not promise a refund; direct to support."

    class ExecutorProbe:
        def __init__(self, agent, tools, **_kwargs):
            registered_tools.extend(tools)

        def invoke(self, payload):
            executor_inputs.append(payload)
            return {"output": "Пожалуйста, уточните это в службе поддержки."}

    monkeypatch.setattr(comment_agent, "lookup_reply_guidance", ToolProbe())
    monkeypatch.setattr(comment_agent, "ChatOpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(comment_agent, "create_tool_calling_agent", lambda *_args: object())
    monkeypatch.setattr(comment_agent, "AgentExecutor", ExecutorProbe)

    answer, policy = comment_agent.generate_reply(
        "test-key",
        platform="test",
        author="user_01",
        tone="Профессиональный",
        comment="Можно вернуть товар?",
    )

    assert answer
    assert "do not promise a refund" in policy
    assert tool_calls == [{"topic": "Можно вернуть товар?"}]
    assert original_tool in registered_tools
    assert executor_inputs[0]["policy_reference"] == policy
