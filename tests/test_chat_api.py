from datetime import timedelta
from uuid import uuid4

import jwt
import httpx
import pytest

from app.api import routes
from app.core import config
from main import create_app


class StubChatService:
    def __init__(self):
        self.calls = []
        self.error = None

    def chat(self, **kwargs):
        if self.error:
            raise self.error
        self.calls.append(kwargs)
        return {
            "session_id": kwargs["session_id"],
            "answer": "Resposta mockada",
            "citations": [
                {"id": 1, "source": "manual.pdf", "page": 10, "score": 0.82}
            ],
        }


@pytest.fixture
def api_client(monkeypatch, rsa_keys):
    _, public_pem = rsa_keys
    monkeypatch.setenv("SPRING_JWT_PUBLIC_KEY", public_pem)
    stub = StubChatService()
    monkeypatch.setattr(routes, "chat_service", stub)
    return create_app(), stub


@pytest.fixture
def anyio_backend():
    return "asyncio"


def client_for(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def valid_payload(**overrides):
    payload = {
        "session_id": str(uuid4()),
        "question": "Qual o efeito do gesso?",
        "recommendation_context": None,
    }
    payload.update(overrides)
    return payload


def auth_header(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.anyio
async def test_chat_requires_bearer_token(api_client):
    app, _ = api_client
    async with client_for(app) as client:
        response = await client.post("/api/ai/chat", json=valid_payload())
    assert response.status_code == 401


@pytest.mark.anyio
async def test_chat_accepts_valid_rs256_token(api_client, make_token):
    app, stub = api_client
    async with client_for(app) as client:
        response = await client.post(
            "/api/ai/chat",
            json=valid_payload(),
            headers=auth_header(make_token()),
        )
    assert response.status_code == 200
    assert response.json()["citations"][0]["source"] == "manual.pdf"
    assert stub.calls[0]["subject"] == "usuario"


@pytest.mark.parametrize(
    "token_factory",
    [
        lambda make_token: "token-invalido",
        lambda make_token: make_token(expires_delta=timedelta(seconds=-1)),
        lambda make_token: make_token(issuer="issuer-incorreto"),
    ],
)
@pytest.mark.anyio
async def test_chat_rejects_invalid_expired_or_wrong_issuer_token(
    api_client,
    make_token,
    token_factory,
):
    app, _ = api_client
    async with client_for(app) as client:
        response = await client.post(
            "/api/ai/chat",
            json=valid_payload(),
            headers=auth_header(token_factory(make_token)),
        )
    assert response.status_code == 401


@pytest.mark.anyio
async def test_chat_rejects_non_rs256_algorithm(api_client):
    app, _ = api_client
    token = jwt.encode(
        {
            "sub": "usuario",
            "iss": "spring-security-jwt",
            "exp": 4102444800,
        },
        "segredo-de-teste-com-tamanho-suficiente",
        algorithm="HS256",
    )
    async with client_for(app) as client:
        response = await client.post(
            "/api/ai/chat",
            json=valid_payload(),
            headers=auth_header(token),
        )
    assert response.status_code == 401


@pytest.mark.anyio
async def test_chat_validates_uuid_and_question(api_client, make_token):
    app, _ = api_client
    async with client_for(app) as client:
        response = await client.post(
            "/api/ai/chat",
            json=valid_payload(session_id="nao-e-uuid", question=" "),
            headers=auth_header(make_token()),
        )
    assert response.status_code == 422


@pytest.mark.anyio
async def test_chat_rejects_oversized_context(api_client, make_token, monkeypatch):
    app, _ = api_client
    monkeypatch.setattr(config, "FERT_AI_MAX_CONTEXT_CHARS", 10)
    async with client_for(app) as client:
        response = await client.post(
            "/api/ai/chat",
            json=valid_payload(
                recommendation_context={
                    "recommendation_id": 1,
                    "general_report": "conteúdo maior que o limite",
                }
            ),
            headers=auth_header(make_token()),
        )
    assert response.status_code == 413


@pytest.mark.anyio
async def test_health_is_public_and_minimal(api_client):
    app, _ = api_client
    async with client_for(app) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_cors_allows_configured_origin(api_client):
    app, _ = api_client
    async with client_for(app) as client:
        response = await client.options(
            "/api/ai/chat",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


@pytest.mark.anyio
async def test_cors_does_not_allow_unknown_origin(api_client):
    app, _ = api_client
    async with client_for(app) as client:
        response = await client.options(
            "/api/ai/chat",
            headers={
                "Origin": "https://origem-invalida.example",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert "access-control-allow-origin" not in response.headers
