import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

from openai import (
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


MAX_ATTEMPTS = 3
JITTER_MAX_SECONDS = 0.25

Result = TypeVar("Result")


class LLMTemporarilyUnavailableError(RuntimeError):
    pass


def _status_code(error: Exception) -> int | None:
    value = getattr(error, "status_code", None)
    return value if isinstance(value, int) else None


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, (APITimeoutError, RateLimitError, InternalServerError)):
        return True
    if isinstance(error, APIStatusError):
        status = _status_code(error)
        return status in (408, 429) or (status is not None and status >= 500)
    return False


def call_with_retry(
    operation: Callable[[], Result],
    *,
    logger: logging.Logger,
) -> Result:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as error:
            if not _is_retryable(error):
                raise

            status = _status_code(error)
            if attempt == MAX_ATTEMPTS:
                logger.warning(
                    "llm_attempt_failed attempt=%d error_type=%s status=%s "
                    "next_delay_seconds=none",
                    attempt,
                    type(error).__name__,
                    status,
                )
                raise LLMTemporarilyUnavailableError(
                    "O provedor de IA está temporariamente indisponível."
                ) from error

            delay = (2 ** (attempt - 1)) + random.uniform(
                0,
                JITTER_MAX_SECONDS,
            )
            logger.warning(
                "llm_attempt_failed attempt=%d error_type=%s status=%s "
                "next_delay_seconds=%.3f",
                attempt,
                type(error).__name__,
                status,
                delay,
            )
            time.sleep(delay)

    raise AssertionError("unreachable")
