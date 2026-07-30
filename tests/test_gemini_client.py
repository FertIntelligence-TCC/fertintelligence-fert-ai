from types import SimpleNamespace

import pytest

from app.core import config
from app.llm import provider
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


class FakeProvider:
    def __init__(self, client, model="gemini-test-model"):
        self._client = client
        self.model = model

    def create_client(self):
        return self._client


def reset_provider_environment(monkeypatch):
    monkeypatch.setattr(config, "LLM_MODEL", None)
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    monkeypatch.setattr(config, "OPENAI_BASE_URL", None)
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(config, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(config, "DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(config, "GEMINI_BASE_URL", GEMINI_BASE_URL)
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-3.5-flash")


def test_provider_client_uses_selected_gemini_configuration(monkeypatch):
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    reset_provider_environment(monkeypatch)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(provider, "OpenAI", fake_openai)

    selected = provider.get_provider_config()
    selected.create_client()

    assert selected.provider == "gemini"
    assert selected.model == "gemini-3.5-flash"
    assert captured == {
        "api_key": "test-key",
        "base_url": GEMINI_BASE_URL,
        "timeout": 12.0,
        "max_retries": 0,
    }


def test_provider_client_uses_selected_deepseek_configuration(monkeypatch):
    reset_provider_environment(monkeypatch)
    monkeypatch.setattr(config, "LLM_PROVIDER", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "deepseek-test-key")

    selected = provider.get_provider_config()

    assert selected.provider == "deepseek"
    assert selected.api_key == "deepseek-test-key"
    assert selected.base_url == "https://api.deepseek.com"
    assert selected.model == "deepseek-chat"


@pytest.mark.parametrize("provider_name", ["gemini", "deepseek"])
def test_provider_rejects_missing_selected_key(monkeypatch, provider_name):
    reset_provider_environment(monkeypatch)
    monkeypatch.setattr(config, "LLM_PROVIDER", provider_name)

    with pytest.raises(RuntimeError, match="chave do provedor de IA"):
        provider.get_provider_config()


def test_provider_accepts_generic_openai_overrides(monkeypatch):
    reset_provider_environment(monkeypatch)
    monkeypatch.setattr(config, "LLM_PROVIDER", "deepseek")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "generic-test-key")
    monkeypatch.setattr(config, "OPENAI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setattr(config, "LLM_MODEL", "custom-model")

    selected = provider.get_provider_config()

    assert selected.api_key == "generic-test-key"
    assert selected.base_url == "https://gateway.example/v1"
    assert selected.model == "custom-model"


def test_provider_specific_key_takes_precedence_over_generic_key(monkeypatch):
    reset_provider_environment(monkeypatch)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "generic-test-key")

    assert provider.get_provider_config().api_key == "gemini-test-key"


def test_provider_rejects_unknown_provider(monkeypatch):
    reset_provider_environment(monkeypatch)
    monkeypatch.setattr(config, "LLM_PROVIDER", "unknown")

    with pytest.raises(RuntimeError, match="LLM_PROVIDER"):
        provider.get_provider_config()


def test_chat_completion_uses_model_messages_and_parses_content(monkeypatch):
    completions = FakeCompletions(content="Resposta agronômica")
    selected = FakeProvider(FakeClient(completions))
    monkeypatch.setattr(agent, "get_provider_config", lambda: selected)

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
    selected = FakeProvider(FakeClient(completions))
    monkeypatch.setattr(agent, "get_provider_config", lambda: selected)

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
    selected = FakeProvider(FakeClient(completions))
    monkeypatch.setattr(agent, "get_provider_config", lambda: selected)

    with pytest.raises(type(provider_error), match=str(provider_error)):
        agent.complete_prompt("Pergunta")


def test_narrative_uses_gemini_model_and_parses_content(monkeypatch):
    completions = FakeCompletions(content="Laudo revisado")
    selected = FakeProvider(FakeClient(completions))
    monkeypatch.setattr(narrative, "get_provider_config", lambda: selected)
    monkeypatch.setattr(narrative, "retrieve_sources", lambda *_args, **_kwargs: [])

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
    selected = FakeProvider(FakeClient(completions))
    monkeypatch.setattr(narrative, "get_provider_config", lambda: selected)
    monkeypatch.setattr(narrative, "retrieve_sources", lambda *_args, **_kwargs: [])
    original = "Laudo original com conteúdo técnico."

    result = narrative.improve_recommendation_narrative(original)

    assert result["improved_report"] == original
    assert result["sources_used"] == 0
    assert result["citations"] == []
