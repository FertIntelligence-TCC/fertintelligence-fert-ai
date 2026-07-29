from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.chat.schemas import ChatRequest, ChatResponse, context_as_dict
from app.chat.service import ChatService
from app.chat.session_store import (
    ExpiringSessionStore,
    SessionCapacityError,
    SessionContextConflictError,
    SessionMessageLimitError,
)
from app.core import config
from app.rag.retriever import retrieve_sources
from app.recommendation.schemas import RecommendationRequest, RecommendationResponse, NarrativeRequest, NarrativeResponse
from app.recommendation.service import generate_recommendation
from app.recommendation.narrative import improve_recommendation_narrative
from app.security.auth import AuthenticatedUser, require_authenticated_user


router = APIRouter(prefix="/api/ai", tags=["Agronomic AI"])


class RetrieveRequest(BaseModel):
    question: str
    top_k: int = 5


chat_service = ChatService(
    session_store=ExpiringSessionStore(
        ttl_minutes=config.FERT_AI_SESSION_TTL_MINUTES,
        max_sessions=config.FERT_AI_MAX_SESSIONS,
        max_messages=config.FERT_AI_MAX_MESSAGES_PER_SESSION,
    )
)


@router.get("/health")
def health():
    return {"status": "ok", "service": "fertintelligence-fert-ai"}


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    if len(request.question) > config.FERT_AI_MAX_QUESTION_CHARS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "A pergunta excede o limite de "
                f"{config.FERT_AI_MAX_QUESTION_CHARS} caracteres."
            ),
        )

    context = context_as_dict(request.recommendation_context)
    if (
        context is not None
        and len(context["general_report"]) > config.FERT_AI_MAX_CONTEXT_CHARS
    ):
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                "A recomendação excede o limite de "
                f"{config.FERT_AI_MAX_CONTEXT_CHARS} caracteres."
            ),
        )

    try:
        return chat_service.chat(
            subject=user.subject,
            session_id=str(request.session_id),
            question=request.question,
            recommendation_context=context,
        )
    except SessionContextConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (SessionCapacityError, SessionMessageLimitError) as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Não foi possível obter uma resposta do modelo.",
        ) from exc


@router.post("/retrieve")
def retrieve(request: RetrieveRequest):
    return {
        "question": request.question,
        "sources": retrieve_sources(request.question, request.top_k),
    }


@router.post("/recommendation", response_model=RecommendationResponse)
def recommendation(request: RecommendationRequest):
    return generate_recommendation(request)

@router.post("/recommendation/narrative", response_model=NarrativeResponse)
def recommendation_narrative(request: NarrativeRequest):
    return improve_recommendation_narrative(request.technical_report)
