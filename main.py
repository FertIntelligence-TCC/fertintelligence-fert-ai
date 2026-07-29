from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as ai_router
from app.core.config import get_allowed_origins


def create_app() -> FastAPI:
    application = FastAPI(
        title="FertIntelligence Fert AI",
        description="Microserviço RAG agronômico com DeepSeek para o FertIntelligence.",
        version="0.2.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    application.include_router(ai_router)

    @application.get("/health")
    async def public_health():
        return {"status": "ok"}

    @application.get("/")
    async def root():
        return {
            "status": "ok",
            "service": "fertintelligence-fert-ai",
            "health": "/health",
        }

    return application


app = create_app()
