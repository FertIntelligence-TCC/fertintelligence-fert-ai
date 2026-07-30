import logging
from types import SimpleNamespace

import httpx
import pytest
from openai import (
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from app.llm import retry
from app.rag import agent
from app.recommendation import narrative


logger = logging.getLogger("test.llm.retry")


def api_error(error_type, status: int):
    request = httpx.Request("POST", "https://provider.invalid/chat/completions")
    response = httpx.Response(status, request=request)
    return error_type("simulated provider failure", response=response, body=None)


def timeout_error():
    request = httpx.Request("POST", "https://provider.invalid/chat/completions")
    return APITimeoutError(request=request)


@pytest.fixture
def retry_spies(monkeypatch):
    sleeps = []
    monkeypatch.setattr(retry.time, "sleep", sleeps.append)
    monkeypatch.setattr(retry.random, "uniform", lambda _start, _end: 0.1)
    return sleeps


def operation_with(outcomes):
    pending = iter(outcomes)

    def operation():
        outcome = next(pending)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return operation


@pytest.mark.parametrize(
    "error",
    [
        api_error(InternalServerError, 503),
        api_error(RateLimitError, 429),
        timeout_error(),
    ],
    ids=["503", "429", "timeout"],
)
def test_retryable_error_is_retried_then_succeeds(error, retry_spies):
    result = retry.call_with_retry(
        operation_with([error, "success"]),
        logger=logger,
    )

    assert result == "success"
    assert retry_spies == [1.1]


def test_three_503_errors_raise_controlled_unavailability(retry_spies):
    errors = [api_error(InternalServerError, 503) for _ in range(3)]
    operation = operation_with(errors)

    with pytest.raises(
        retry.LLMTemporarilyUnavailableError,
        match="temporariamente indisponível",
    ):
        retry.call_with_retry(operation, logger=logger)

    assert retry_spies == [1.1, 2.1]


@pytest.mark.parametrize(
    "error",
    [
        api_error(AuthenticationError, 401),
        api_error(BadRequestError, 400),
    ],
    ids=["401", "400"],
)
def test_non_retryable_status_is_not_retried(error, retry_spies):
    calls = 0

    def operation():
        nonlocal calls
        calls += 1
        raise error

    with pytest.raises(type(error)):
        retry.call_with_retry(operation, logger=logger)

    assert calls == 1
    assert retry_spies == []


class FailingCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        raise api_error(InternalServerError, 503)


class FakeClient:
    def __init__(self, completions):
        self.chat = SimpleNamespace(completions=completions)


class FakeProvider:
    model = "gemini-test-model"

    def __init__(self, client):
        self._client = client

    def create_client(self):
        return self._client


def test_chat_raises_controlled_error_after_retries(monkeypatch, retry_spies):
    completions = FailingCompletions()
    selected = FakeProvider(FakeClient(completions))
    monkeypatch.setattr(agent, "get_provider_config", lambda: selected)

    with pytest.raises(
        retry.LLMTemporarilyUnavailableError,
        match="temporariamente indisponível",
    ):
        agent.complete_prompt("Pergunta")

    assert completions.calls == 3
    assert retry_spies == [1.1, 2.1]


def test_narrative_preserves_fallback_after_retries(monkeypatch, retry_spies):
    completions = FailingCompletions()
    selected = FakeProvider(FakeClient(completions))
    monkeypatch.setattr(narrative, "get_provider_config", lambda: selected)
    monkeypatch.setattr(narrative, "retrieve_sources", lambda *_args, **_kwargs: [])
    original = "Laudo original com conteúdo técnico."

    result = narrative.improve_recommendation_narrative(original)

    assert result["improved_report"] == original
    assert completions.calls == 3
    assert retry_spies == [1.1, 2.1]
