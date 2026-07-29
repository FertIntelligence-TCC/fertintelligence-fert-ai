from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Any, Callable


class SessionContextConflictError(RuntimeError):
    pass


class SessionCapacityError(RuntimeError):
    pass


class SessionMessageLimitError(RuntimeError):
    pass


@dataclass
class SessionRecord:
    recommendation_context: dict[str, Any] | None
    messages: list[dict[str, str]] = field(default_factory=list)
    expires_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ExpiringSessionStore:
    def __init__(
        self,
        *,
        ttl_minutes: int,
        max_sessions: int,
        max_messages: int,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._ttl = timedelta(minutes=max(1, ttl_minutes))
        self._max_sessions = max(1, max_sessions)
        self._max_messages = max(2, max_messages)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sessions: dict[str, SessionRecord] = {}
        self._lock = RLock()

    def _key(self, subject: str, session_id: str) -> str:
        return f"{subject}:{session_id}"

    def _cleanup_expired(self, now: datetime) -> None:
        expired_keys = [
            key
            for key, record in self._sessions.items()
            if record.expires_at <= now
        ]
        for key in expired_keys:
            self._sessions.pop(key, None)

    def begin_turn(
        self,
        *,
        subject: str,
        session_id: str,
        recommendation_context: dict[str, Any] | None,
    ) -> SessionRecord:
        with self._lock:
            now = self._clock()
            self._cleanup_expired(now)
            key = self._key(subject, session_id)
            record = self._sessions.get(key)

            if record is None:
                if len(self._sessions) >= self._max_sessions:
                    raise SessionCapacityError(
                        "O limite temporário de sessões foi atingido."
                    )
                record = SessionRecord(
                    recommendation_context=recommendation_context,
                    expires_at=now + self._ttl,
                )
                self._sessions[key] = record
            elif recommendation_context is not None:
                is_retry_before_first_answer = (
                    not record.messages
                    and record.recommendation_context == recommendation_context
                )
                if not is_retry_before_first_answer:
                    raise SessionContextConflictError(
                        "Esta sessão já foi iniciada. Crie uma nova sessão para trocar a recomendação."
                    )

            if len(record.messages) + 2 > self._max_messages:
                raise SessionMessageLimitError(
                    "O limite de mensagens desta sessão foi atingido."
                )

            record.expires_at = now + self._ttl
            return SessionRecord(
                recommendation_context=record.recommendation_context,
                messages=[dict(message) for message in record.messages],
                expires_at=record.expires_at,
            )

    def finish_turn(
        self,
        *,
        subject: str,
        session_id: str,
        question: str,
        answer: str,
    ) -> None:
        with self._lock:
            now = self._clock()
            self._cleanup_expired(now)
            record = self._sessions.get(self._key(subject, session_id))
            if record is None:
                return
            record.messages.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
            record.expires_at = now + self._ttl

    def active_session_count(self) -> int:
        with self._lock:
            self._cleanup_expired(self._clock())
            return len(self._sessions)
