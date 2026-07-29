from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RecommendationContext(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    recommendation_id: int = Field(gt=0)
    general_report: str = Field(min_length=1)
    crop: str | None = Field(default=None, max_length=200)
    property: str | None = Field(default=None, max_length=200)
    plot: str | None = Field(default=None, max_length=200)
    year: int | None = Field(default=None, ge=1900, le=2200)

    @field_validator("general_report")
    @classmethod
    def validate_general_report(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("general_report não pode ser vazio")
        return normalized


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: UUID
    question: str = Field(min_length=1)
    recommendation_context: RecommendationContext | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question não pode ser vazia")
        return normalized


class Citation(BaseModel):
    id: int | None = None
    source: str | None = None
    page: int | None = None
    score: float | None = None


class ChatResponse(BaseModel):
    session_id: UUID
    answer: str
    citations: list[Citation] = Field(default_factory=list)


def context_as_dict(context: RecommendationContext | None) -> dict[str, Any] | None:
    return context.model_dump() if context is not None else None
