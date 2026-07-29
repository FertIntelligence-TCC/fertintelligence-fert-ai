from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.chat.service import ChatService
from app.chat.session_store import (
    ExpiringSessionStore,
    SessionContextConflictError,
    SessionMessageLimitError,
)


class RecordingGraph:
    def __init__(self):
        self.states = []

    def invoke(self, state):
        self.states.append(state)
        return {**state, "answer": "Resposta", "citations": []}


def create_service(*, clock=None, max_messages=50):
    graph = RecordingGraph()
    store = ExpiringSessionStore(
        ttl_minutes=60,
        max_sessions=10,
        max_messages=max_messages,
        clock=clock,
    )
    return ChatService(session_store=store, graph=graph), graph, store


def context(recommendation_id=1):
    return {
        "recommendation_id": recommendation_id,
        "general_report": "Recomendação Geral",
        "crop": "Milho",
    }


def ask(service, *, subject="usuario", session_id=None, recommendation_context=None):
    return service.chat(
        subject=subject,
        session_id=session_id or str(uuid4()),
        question="Pergunta",
        recommendation_context=recommendation_context,
    )


def test_first_context_is_remembered_and_not_required_again():
    service, graph, _ = create_service()
    session_id = str(uuid4())
    ask(service, session_id=session_id, recommendation_context=context())
    ask(service, session_id=session_id)

    assert graph.states[0]["recommendation_context"]["recommendation_id"] == 1
    assert graph.states[1]["recommendation_context"]["recommendation_id"] == 1
    assert graph.states[1]["messages"] == [
        {"role": "user", "content": "Pergunta"},
        {"role": "assistant", "content": "Resposta"},
    ]


def test_context_cannot_be_replaced_in_same_session():
    service, _, _ = create_service()
    session_id = str(uuid4())
    ask(service, session_id=session_id, recommendation_context=context(1))
    with pytest.raises(SessionContextConflictError):
        ask(service, session_id=session_id, recommendation_context=context(2))


def test_same_context_can_be_retried_before_first_success():
    class FailingOnceGraph:
        def __init__(self):
            self.calls = 0

        def invoke(self, state):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("falha transitória")
            return {**state, "answer": "Resposta", "citations": []}

    store = ExpiringSessionStore(
        ttl_minutes=60,
        max_sessions=10,
        max_messages=50,
    )
    graph = FailingOnceGraph()
    service = ChatService(session_store=store, graph=graph)
    session_id = str(uuid4())

    with pytest.raises(RuntimeError, match="transitória"):
        ask(service, session_id=session_id, recommendation_context=context(1))

    ask(service, session_id=session_id, recommendation_context=context(1))
    assert graph.calls == 2


def test_new_session_can_use_another_recommendation():
    service, graph, _ = create_service()
    ask(service, session_id=str(uuid4()), recommendation_context=context(1))
    ask(service, session_id=str(uuid4()), recommendation_context=context(2))
    assert [state["recommendation_context"]["recommendation_id"] for state in graph.states] == [1, 2]


def test_same_uuid_is_isolated_between_users():
    service, graph, store = create_service()
    session_id = str(uuid4())
    ask(
        service,
        subject="usuario-a",
        session_id=session_id,
        recommendation_context=context(1),
    )
    ask(
        service,
        subject="usuario-b",
        session_id=session_id,
        recommendation_context=context(2),
    )
    assert store.active_session_count() == 2
    assert [state["recommendation_context"]["recommendation_id"] for state in graph.states] == [1, 2]


def test_free_chat_has_no_recommendation_context():
    service, graph, _ = create_service()
    ask(service)
    assert graph.states[0]["recommendation_context"] is None


def test_expired_memory_is_removed():
    now = [datetime(2026, 7, 29, tzinfo=timezone.utc)]
    service, graph, store = create_service(clock=lambda: now[0])
    session_id = str(uuid4())
    ask(service, session_id=session_id, recommendation_context=context())
    now[0] += timedelta(minutes=61)
    ask(service, session_id=session_id)
    assert store.active_session_count() == 1
    assert graph.states[1]["messages"] == []
    assert graph.states[1]["recommendation_context"] is None


def test_message_limit_is_enforced():
    service, _, _ = create_service(max_messages=2)
    session_id = str(uuid4())
    ask(service, session_id=session_id)
    with pytest.raises(SessionMessageLimitError):
        ask(service, session_id=session_id)
