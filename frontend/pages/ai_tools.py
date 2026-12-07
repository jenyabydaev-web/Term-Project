from __future__ import annotations

import os
import time

import requests
import streamlit as st

from backend.services.comment_agent import generate_reply
from backend.services.rag import answer_question, index_documents


TONES = ["Дружелюбный", "Нейтральный", "Профессиональный", "Краткий"]


def _setting(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, "")).strip()


def _api_key() -> str:
    return _setting("GEMINI_API_KEY")


def _fastapi_base_url() -> str:
    return _setting("FASTAPI_BASE_URL").rstrip("/")


def _show_key_setup() -> None:
    st.warning("Для работы с Gemini добавьте GEMINI_API_KEY в секреты приложения Streamlit Cloud.")
    st.caption('В разделе Manage app → Settings → Secrets добавьте строку: GEMINI_API_KEY = "ваш_ключ"')
    st.caption("Не отправляйте ключ в чат и не добавляйте его в GitHub.")


def _api_request(method: str, path: str, payload: dict[str, object] | None = None) -> dict[str, object]:
    base_url = _fastapi_base_url()
    if not base_url:
        raise RuntimeError("Не задан FASTAPI_BASE_URL. Подключите адрес FastAPI в Secrets приложения Streamlit.")
    try:
        response = requests.request(method, f"{base_url}{path}", json=payload, timeout=12)
        response.raise_for_status()
    except requests.HTTPError as exc:
        try:
            detail = response.json()
        except ValueError:
            detail = response.text[:500]
        raise RuntimeError(f"FastAPI вернул HTTP {response.status_code}: {detail}") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Не удалось подключиться к FastAPI по адресу {base_url}: {exc}") from exc
    result = response.json() if response.content else {}
    if not isinstance(result, dict):
        raise RuntimeError("FastAPI вернул данные в неожиданном формате.")
    return result


def _show_backend_setup() -> bool:
    if _fastapi_base_url():
        return True
    return False


def _render_comment_dashboard() -> None:
    st.subheader("Дашборд комментариев и история ответов")
    if not _show_backend_setup():
        return
    if st.button("Обновить историю", key="refresh_comment_history"):
        st.rerun()
    try:
        data = _api_request("GET", "/api/comments")
    except Exception as exc:
        st.error(str(exc))
        return

    counts = data.get("counts", {})
    if not isinstance(counts, dict):
        counts = {}
    columns = st.columns(5)
    for column, key, label in zip(
        columns,
        ("total", "pending", "processing", "completed", "failed"),
        ("Всего", "Ожидают", "В обработке", "Завершены", "Ошибки"),
    ):
        column.metric(label, int(counts.get(key, 0)))

    items = data.get("items", [])
    if not isinstance(items, list) or not items:
        st.info("Пока нет входящих комментариев. Отправьте пример через вкладку «Тест вебхука».")
        return
    display_rows = [
        {
            "comment_id": row.get("comment_id"),
            "author": row.get("author"),
            "content": row.get("content"),
            "status": row.get("status"),
            "ai_reply": row.get("ai_reply"),
            "received_at": row.get("received_at"),
            "processed_at": row.get("processed_at"),
        }
        for row in items
        if isinstance(row, dict)
    ]
    st.dataframe(display_rows, width="stretch", hide_index=True)
    ids = [str(row.get("comment_id", "")) for row in items if isinstance(row, dict)]
    if ids:
        selected_id = st.selectbox("Подробности и история конкретного ответа", ids)
        selected = next((row for row in items if row.get("comment_id") == selected_id), None)
        if selected:
            st.json(selected)


def _render_webhook_simulator() -> None:
    st.subheader("Симулятор запроса вебхука")
    st.caption("Отправляет тестовое событие в POST /webhook/comment и сохраняет его в SQLite.")
    if not _show_backend_setup():
        return
    try:
        current_settings = _api_request("GET", "/api/settings")
    except Exception as exc:
        st.error(f"Не удалось прочитать настройки FastAPI: {exc}")
        return
    default_tone = current_settings.get("default_tone", TONES[0])
    if "webhook_simulator_comment_id" not in st.session_state:
        st.session_state["webhook_simulator_comment_id"] = f"demo-{int(time.time())}"
    with st.form("webhook_simulator_form"):
        left, right = st.columns(2)
        comment_id = left.text_input("Comment ID *", key="webhook_simulator_comment_id")
        post_id = left.text_input("Post ID *", value="post-213")
        author = left.text_input("Автор *", value="user_01")
        platform = right.selectbox("Площадка", ["Instagram", "YouTube", "TikTok", "test"])
        comment = right.text_area("Комментарий *", value="Можно подробнее рассказать об этом?")
        tone = st.selectbox(
            "Тон ответа",
            TONES,
            index=TONES.index(default_tone) if default_tone in TONES else 0,
            key="webhook_simulator_tone",
        )
        extra_context = st.text_input("Контекст от владельца страницы (необязательно)")
        submitted = st.form_submit_button("Отправить событие вебхука", type="primary")
    if submitted:
        payload = {
            "comment_id": comment_id,
            "post_id": post_id,
            "author": author,
            "platform": platform,
            "content": comment,
            "tone": tone,
            "extra_context": extra_context,
        }
        try:
            result = _api_request("POST", "/webhook/comment", payload)
            st.success(f"Вебхук принят. Статус: {result.get('status', 'unknown')}.")
            st.json(result)
            st.caption("Откройте «Дашборд комментариев» и обновите историю, чтобы увидеть ход обработки.")
        except Exception as exc:
            st.error(f"Не удалось отправить вебхук: {exc}")


def _render_comment_settings() -> None:
    st.subheader("Настройки системы")
    if not _show_backend_setup():
        return
    try:
        current = _api_request("GET", "/api/settings")
    except Exception as exc:
        st.error(str(exc))
        return
    with st.form("comment_settings_form"):
        enabled = st.checkbox(
            "Разрешить генерацию AI-ответов для новых комментариев",
            value=bool(current.get("auto_reply_enabled", True)),
        )
        default_tone = st.selectbox(
            "Тон по умолчанию",
            TONES,
            index=TONES.index(current.get("default_tone", TONES[0]))
            if current.get("default_tone", TONES[0]) in TONES else 0,
        )
        saved = st.form_submit_button("Сохранить настройки", type="primary")
    if saved:
        try:
            updated = _api_request(
                "PATCH",
                "/api/settings",
                {"auto_reply_enabled": enabled, "default_tone": default_tone},
            )
            st.success("Настройки сохранены в FastAPI.")
            st.json(updated)
        except Exception as exc:
            st.error(f"Не удалось сохранить настройки: {exc}")
    st.caption(
        "Когда генерация отключена, новые события записываются со статусом pending и не отправляются в Gemini. "
        "Ответы не публикуются в соцсетях автоматически."
    )


def _render_manual_reply() -> None:
    st.subheader("Черновик ответа")
    st.caption("Сгенерированный текст нужно проверить и вручную опубликовать в социальной сети.")
    key = _api_key()
    try:
        saved_default_tone = (
            _api_request("GET", "/api/settings").get("default_tone", TONES[0])
            if _fastapi_base_url() else TONES[0]
        )
    except Exception:
        saved_default_tone = TONES[0]
    with st.form("comment_reply_form"):
        platform = st.selectbox("Площадка", ["Instagram", "YouTube", "TikTok", "Другая"])
        author = st.text_input("Имя автора комментария (необязательно)")
        tone = st.selectbox(
            "Тон ответа",
            TONES,
            index=TONES.index(saved_default_tone) if saved_default_tone in TONES else 0,
            key="manual_reply_tone",
        )
        comment = st.text_area("Комментарий", placeholder="Введите комментарий, на который нужно ответить…", max_chars=2000)
        extra = st.text_input("Что важно упомянуть (необязательно)")
        submitted = st.form_submit_button("Сгенерировать ответ", type="primary")

    if submitted:
        st.session_state.pop("comment_reply", None)
        if not comment.strip():
            st.warning("Введите текст комментария.")
        elif not key:
            _show_key_setup()
        else:
            with st.spinner("Gemini готовит черновик…"):
                try:
                    reply, _ = generate_reply(
                        key,
                        platform=platform,
                        author=author,
                        tone=tone,
                        comment=comment.strip(),
                        extra_context=extra.strip(),
                    )
                    st.session_state["comment_reply"] = reply
                except Exception as exc:
                    st.error(f"Не удалось сформировать ответ через Gemini: {exc}")
    if st.session_state.get("comment_reply"):
        st.success("Черновик ответа")
        st.text_area("Проверьте и скопируйте ответ", value=st.session_state["comment_reply"], height=120)
        st.caption("Ответ сформирован LangChain-агентом с проверкой встроенных правил ответа.")


def render_comment_assistant() -> None:
    st.title("Gemini · Comment assistant")
    st.caption("Получение комментариев через вебхук, история статусов и безопасные черновики ответов.")
    if _fastapi_base_url():
        st.caption("FastAPI: " + _fastapi_base_url())
    else:
        st.info(
            "Для панели вебхука, истории и системных настроек нужен FastAPI backend. "
            "Добавьте его публичный адрес как FASTAPI_BASE_URL в Secrets Streamlit."
        )
    dashboard_tab, webhook_tab, settings_tab, draft_tab = st.tabs(
        ["Дашборд", "Тест вебхука", "Системные настройки", "Черновик ответа"]
    )
    with dashboard_tab:
        _render_comment_dashboard()
    with webhook_tab:
        _render_webhook_simulator()
    with settings_tab:
        _render_comment_settings()
    with draft_tab:
        _render_manual_reply()


def render_document_qa() -> None:
    st.title("Document Q&A · RAG")
    st.caption("Загрузите документы, найдите близкие фрагменты по смыслу и задайте вопрос с опорой на источники.")
    key = _api_key()
    if not key:
        _show_key_setup()
        return

    uploads = st.file_uploader(
        "Документы для поиска",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Поддерживаются PDF с текстовым слоем и TXT в UTF-8. Сканированные PDF без OCR не читаются.",
    )
    if st.button("Обработать документы", type="primary", disabled=not uploads):
        docs = [(f.name, f.getvalue()) for f in uploads or []]
        with st.spinner("Извлекаю текст и создаю векторные представления…"):
            try:
                rag_index = index_documents(key, docs)
                if rag_index is None:
                    st.warning("В загруженных файлах не найден текст для обработки.")
                else:
                    st.session_state["rag_index"] = rag_index
                    st.session_state["rag_sources"] = rag_index.sources
                    st.success(f"Готово: {rag_index.chunk_count} фрагментов из {len(rag_index.sources)} файлов.")
            except Exception as exc:
                st.error(f"Не удалось обработать файлы: {exc}")

    rag_index = st.session_state.get("rag_index")
    if rag_index:
        st.caption("В текущей сессии проиндексированы: " + ", ".join(st.session_state.get("rag_sources", [])))
        with st.form("rag_question_form"):
            question = st.text_input("Ваш вопрос", placeholder="Например: какие требования предъявлены к проекту?")
            ask = st.form_submit_button("Найти ответ")
        if ask:
            if not question.strip():
                st.warning("Введите вопрос.")
            else:
                with st.spinner("Ищу релевантные фрагменты и формирую ответ…"):
                    try:
                        answer, refs = answer_question(key, rag_index, question.strip())
                        st.markdown("### Ответ")
                        st.write(answer)
                        with st.expander("Найденные фрагменты и сходство"):
                            st.dataframe(refs, width="stretch", hide_index=True)
                    except Exception as exc:
                        st.error(f"Не удалось получить ответ: {exc}")
