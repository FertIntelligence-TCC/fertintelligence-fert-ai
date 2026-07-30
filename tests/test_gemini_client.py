from types import SimpleNamespace

import pytest

from app.core import config
from app.rag import agent
from app.recommendation import narrative


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class FakeCompletions:
    def __init__(self, *, content: str | None = "Resposta do Gemini", error=None):
        self.content = content
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content),
                )
            ]
        )


class FakeClient:
    def __init__(self, completions: FakeCompletions):
        self.chat = SimpleNamespace(completions=completions)


def test_chat_client_uses_gemini_configuration(monkeypatch):
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GEMINI_BASE_URL", GEMINI_BASE_URL)
    monkeypatch.setattr(agent, "OpenAI", fake_openai)

    agent._create_client()

    assert captured == {
        "api_key": "test-key",
        "base_url": GEMINI_BASE_URL,
        "timeout": 12.0,
        "max_retries": 0,
    }


def test_chat_client_rejects_missing_gemini_key(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(RuntimeError, match="chave do provedor de IA não está configurada"):
        agent._create_client()


def test_chat_completion_uses_model_messages_and_parses_content(monkeypatch):
    completions = FakeCompletions(content="Resposta agronômica")
    monkeypatch.setattr(agent, "_create_client", lambda: FakeClient(completions))
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-test-model")

    result = agent.complete_prompt("Pergunta de teste")

    assert result == "Resposta agronômica"
    assert completions.calls == [
        {
            "model": "gemini-test-model",
            "messages": [
                {
                    "role": "system",
                    "content": "Você é um assistente agronômico técnico e rigoroso com as fontes.",
                },
                {"role": "user", "content": "Pergunta de teste"},
            ],
            "temperature": 0.2,
        }
    ]


def test_chat_completion_returns_empty_string_for_empty_content(monkeypatch):
    completions = FakeCompletions(content=None)
    monkeypatch.setattr(agent, "_create_client", lambda: FakeClient(completions))
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-test-model")

    assert agent.complete_prompt("Pergunta") == ""


@pytest.mark.parametrize(
    "provider_error",
    [
        RuntimeError("authentication failure"),
        RuntimeError("rate limit"),
        TimeoutError("provider timeout"),
    ],
    ids=["authentication", "rate-limit", "timeout"],
)
def test_chat_completion_propagates_provider_errors(monkeypatch, provider_error):
    completions = FakeCompletions(error=provider_error)
    monkeypatch.setattr(agent, "_create_client", lambda: FakeClient(completions))
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-test-model")

    with pytest.raises(type(provider_error), match=str(provider_error)):
        agent.complete_prompt("Pergunta")


def test_narrative_client_uses_gemini_configuration(monkeypatch):
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GEMINI_BASE_URL", GEMINI_BASE_URL)
    monkeypatch.setattr(narrative, "OpenAI", fake_openai)

    narrative._create_client()

    assert captured == {
        "api_key": "test-key",
        "base_url": GEMINI_BASE_URL,
        "timeout": 12.0,
        "max_retries": 0,
    }


def test_narrative_client_rejects_missing_gemini_key(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)

    with pytest.raises(RuntimeError, match="chave do provedor de IA não está configurada"):
        narrative._create_client()


def test_narrative_uses_gemini_model_and_parses_content(monkeypatch):
    completions = FakeCompletions(content="Laudo revisado")
    monkeypatch.setattr(narrative, "_create_client", lambda: FakeClient(completions))
    monkeypatch.setattr(narrative, "retrieve_sources", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-test-model")

    result = narrative.improve_recommendation_narrative(
        "Laudo original com conteúdo técnico."
    )

    assert result["improved_report"] == "Laudo revisado"
    assert completions.calls[0]["model"] == "gemini-test-model"
    assert completions.calls[0]["messages"][0]["role"] == "system"
    assert completions.calls[0]["messages"][1]["role"] == "user"
    assert completions.calls[0]["temperature"] == 0


@pytest.mark.parametrize(
    "provider_error",
    [
        RuntimeError("authentication failure"),
        RuntimeError("rate limit"),
        TimeoutError("provider timeout"),
    ],
    ids=["authentication", "rate-limit", "timeout"],
)
def test_narrative_preserves_original_report_on_provider_failure(
    monkeypatch,
    provider_error,
):
    completions = FakeCompletions(error=provider_error)
    monkeypatch.setattr(narrative, "_create_client", lambda: FakeClient(completions))
    monkeypatch.setattr(narrative, "retrieve_sources", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-test-model")
    original = "Laudo original com conteúdo técnico."

    result = narrative.improve_recommendation_narrative(original)

    assert result["improved_report"] == original
    assert result["sources_used"] == 0
    assert result["citations"] == []
