from typing import Any

from app.chat.graph import build_chat_graph
from app.chat.session_store import ExpiringSessionStore


class ChatService:
    def __init__(self, *, session_store: ExpiringSessionStore, graph=None) -> None:
        self._session_store = session_store
        self._graph = graph or build_chat_graph()

    def chat(
        self,
        *,
        subject: str,
        session_id: str,
        question: str,
        recommendation_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        session = self._session_store.begin_turn(
            subject=subject,
            session_id=session_id,
            recommendation_context=recommendation_context,
        )
        result = self._graph.invoke(
            {
                "messages": session.messages,
                "recommendation_context": session.recommendation_context,
                "retrieved_documents": [],
                "citations": [],
                "user_subject": subject,
                "session_id": session_id,
                "question": question,
                "answer": "",
            }
        )
        answer = str(result.get("answer") or "").strip()
        if not answer:
            raise RuntimeError("O modelo retornou uma resposta vazia.")

        self._session_store.finish_turn(
            subject=subject,
            session_id=session_id,
            question=question,
            answer=answer,
        )
        return {
            "session_id": session_id,
            "answer": answer,
            "citations": result.get("citations") or [],
        }
