#!/usr/bin/env python3
"""Reproduce one Fert-AI provider request without the HTTP or LangGraph layers."""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.chat.prompts import build_chat_prompt
from app.chat.schemas import RecommendationContext, context_as_dict
from app.core import config
from app.llm.provider import ProviderConfig, get_provider_config
from app.rag import agent
from app.rag.retriever import retrieve_sources


SAFE_ERROR_HEADERS = {
    "date",
    "retry-after",
    "server",
    "x-request-id",
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "x-ratelimit-reset",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def approximate_tokens(character_count: int) -> int:
    return math.ceil(character_count / 4)


def public_usage(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if isinstance(usage, dict):
        return usage
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def safe_headers(error: Exception) -> dict[str, str]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {})
    return {
        str(key).lower(): str(value)
        for key, value in headers.items()
        if str(key).lower() in SAFE_ERROR_HEADERS
    }


def safe_error_message(error: Exception) -> str:
    message = str(error)
    for configured_key in (
        config.GEMINI_API_KEY,
        config.DEEPSEEK_API_KEY,
        config.OPENAI_API_KEY,
    ):
        if configured_key:
            message = message.replace(configured_key, "<redacted>")
    return message[:500]


class InstrumentedCompletions:
    def __init__(self, delegate: Any, metrics: dict[str, Any]) -> None:
        self._delegate = delegate
        self._metrics = metrics
        self.call_count = 0

    def create(self, **kwargs):
        self.call_count += 1
        if self.call_count != 1:
            raise RuntimeError("O experimento permite somente uma chamada ao provedor.")

        messages = kwargs.get("messages") or []
        message_metrics = [
            {
                "role": message.get("role"),
                "content_type": type(message.get("content")).__name__,
                "characters": len(str(message.get("content") or "")),
            }
            for message in messages
        ]
        total_characters = sum(item["characters"] for item in message_metrics)
        self._metrics["request"] = {
            "model": kwargs.get("model"),
            "temperature": kwargs.get("temperature"),
            "message_count": len(messages),
            "roles": [item["role"] for item in message_metrics],
            "messages": message_metrics,
            "total_message_characters": total_characters,
            "estimated_tokens": approximate_tokens(total_characters),
            "payload_fields": sorted(kwargs),
            "stream": bool(kwargs.get("stream", False)),
            "tools": "tools" in kwargs,
            "response_format": "response_format" in kwargs,
            "max_tokens": kwargs.get("max_tokens"),
            "seed": kwargs.get("seed"),
            "top_p": kwargs.get("top_p"),
            "frequency_penalty": kwargs.get("frequency_penalty"),
            "presence_penalty": kwargs.get("presence_penalty"),
        }

        started_at = utc_now()
        started = perf_counter()
        self._metrics["call_started_at"] = started_at
        try:
            response = self._delegate.create(**kwargs)
        except Exception as error:
            elapsed = perf_counter() - started
            self._metrics["call_finished_at"] = utc_now()
            self._metrics["latency_seconds"] = round(elapsed, 6)
            self._metrics["result"] = {
                "status": getattr(error, "status_code", None),
                "error_type": type(error).__name__,
                "error_message": safe_error_message(error),
                "headers": safe_headers(error),
            }
            raise

        elapsed = perf_counter() - started
        choice = response.choices[0] if getattr(response, "choices", None) else None
        usage = public_usage(getattr(response, "usage", None))
        self._metrics["call_finished_at"] = utc_now()
        self._metrics["latency_seconds"] = round(elapsed, 6)
        self._metrics["result"] = {
            "status": 200,
            "response_id": getattr(response, "id", None),
            "model": getattr(response, "model", None),
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": usage,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": (usage or {}).get("completion_tokens"),
            "response_content_characters": len(
                str(getattr(getattr(choice, "message", None), "content", "") or "")
            ),
        }
        return response


class InstrumentedClient:
    def __init__(self, client: Any, metrics: dict[str, Any]) -> None:
        completions = InstrumentedCompletions(client.chat.completions, metrics)
        self.chat = type("InstrumentedChat", (), {"completions": completions})()


class InstrumentedProvider:
    def __init__(
        self,
        provider: ProviderConfig,
        client: Any,
        metrics: dict[str, Any],
    ) -> None:
        self.model = provider.model
        self._client = client
        self._metrics = metrics

    def create_client(self) -> InstrumentedClient:
        return InstrumentedClient(self._client, self._metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa uma única reprodução do payload LLM do Fert-AI."
    )
    parser.add_argument("--question", required=True)
    parser.add_argument("--recommendation-file", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    recommendation_context = None
    recommendation_characters = 0
    if args.recommendation_file is not None:
        report = args.recommendation_file.read_text(encoding="utf-8")
        recommendation_characters = len(report)
        recommendation_context = context_as_dict(
            RecommendationContext(
                recommendation_id=1,
                general_report=report,
            )
        )

    retrieval_started = perf_counter()
    sources = retrieve_sources(args.question, 5)
    retrieval_seconds = perf_counter() - retrieval_started

    prompt_started = perf_counter()
    prompt = build_chat_prompt(
        question=args.question,
        recommendation_context=recommendation_context,
        sources=sources,
        messages=[],
    )
    prompt_build_seconds = perf_counter() - prompt_started

    try:
        selected_provider = get_provider_config()
    except RuntimeError as error:
        metrics = {
            "scenario": (
                "recommendation"
                if recommendation_context is not None
                else "simple"
            ),
            "provider_call_count": 0,
            "result": {
                "status": None,
                "error_type": "ConfigurationError",
                "error_message": safe_error_message(error),
                "headers": {},
            },
        }
        print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))
        return 2

    metrics: dict[str, Any] = {
        "scenario": (
            "recommendation"
            if recommendation_context is not None
            else "simple"
        ),
        "configuration": {
            "provider": selected_provider.provider,
            "model": selected_provider.model,
            "base_url": selected_provider.base_url,
            "timeout_seconds": 12.0,
            "temperature": 0.2,
        },
        "preparation": {
            "rag_documents": len(sources),
            "rag_document_characters": [
                len(str(source.get("preview") or "")) for source in sources
            ],
            "rag_total_characters": sum(
                len(str(source.get("preview") or "")) for source in sources
            ),
            "recommendation_context_characters": recommendation_characters,
            "prompt_characters": len(prompt),
            "prompt_lines": prompt.count("\n") + 1,
            "estimated_prompt_tokens": approximate_tokens(len(prompt)),
            "retrieval_seconds": round(retrieval_seconds, 6),
            "prompt_build_seconds": round(prompt_build_seconds, 6),
        },
    }

    client = selected_provider.create_client()
    original_get_provider_config = agent.get_provider_config
    original_retry = agent.call_with_retry
    agent.get_provider_config = lambda: InstrumentedProvider(
        selected_provider,
        client,
        metrics,
    )
    agent.call_with_retry = lambda operation, logger: operation()
    exit_code = 0
    try:
        agent.complete_prompt(prompt)
    except Exception:
        exit_code = 1
    finally:
        agent.get_provider_config = original_get_provider_config
        agent.call_with_retry = original_retry

    metrics["provider_call_count"] = 1
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
