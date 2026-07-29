from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from app.chat.prompts import build_chat_prompt
from app.rag.agent import complete_prompt
from app.rag.retriever import retrieve_sources


class ChatGraphState(TypedDict):
    messages: list[dict[str, str]]
    recommendation_context: dict[str, Any] | None
    retrieved_documents: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    user_subject: str
    session_id: str
    question: str
    answer: str


Retriever = Callable[[str, int], list[dict[str, Any]]]
Completer = Callable[[str], str]


def build_chat_graph(
    *,
    retriever: Retriever = retrieve_sources,
    completer: Completer = complete_prompt,
):
    def answer_with_rag(state: ChatGraphState) -> dict[str, Any]:
        try:
            sources = retriever(state["question"], 5)
        except FileNotFoundError:
            sources = []

        prompt = build_chat_prompt(
            question=state["question"],
            recommendation_context=state.get("recommendation_context"),
            sources=sources,
            messages=state.get("messages", []),
        )
        answer = completer(prompt)
        citations = [
            {
                "id": index,
                "source": source.get("source"),
                "page": source.get("page"),
                "score": source.get("score"),
            }
            for index, source in enumerate(sources, start=1)
        ]
        return {
            "retrieved_documents": sources,
            "citations": citations,
            "answer": answer,
        }

    builder = StateGraph(ChatGraphState)
    builder.add_node("answer_with_rag", answer_with_rag)
    builder.add_edge(START, "answer_with_rag")
    builder.add_edge("answer_with_rag", END)
    return builder.compile()
