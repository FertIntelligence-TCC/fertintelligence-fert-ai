import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
DOCS_DIR = BASE_DIR / "docs"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

load_dotenv(BASE_DIR / ".env")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = os.getenv(
    "GEMINI_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/",
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "250"))
TOP_K = int(os.getenv("TOP_K", "5"))

SPRING_JWT_ISSUER = os.getenv("SPRING_JWT_ISSUER", "spring-security-jwt")
SPRING_JWT_PUBLIC_KEY = os.getenv("SPRING_JWT_PUBLIC_KEY")
SPRING_JWT_PUBLIC_KEY_PATH = os.getenv("SPRING_JWT_PUBLIC_KEY_PATH")

FERT_AI_SESSION_TTL_MINUTES = int(os.getenv("FERT_AI_SESSION_TTL_MINUTES", "60"))
FERT_AI_MAX_SESSIONS = int(os.getenv("FERT_AI_MAX_SESSIONS", "500"))
FERT_AI_MAX_MESSAGES_PER_SESSION = int(
    os.getenv("FERT_AI_MAX_MESSAGES_PER_SESSION", "50")
)
FERT_AI_MAX_QUESTION_CHARS = int(os.getenv("FERT_AI_MAX_QUESTION_CHARS", "4000"))
FERT_AI_MAX_CONTEXT_CHARS = int(os.getenv("FERT_AI_MAX_CONTEXT_CHARS", "120000"))


def get_allowed_origins() -> list[str]:
    raw_origins = os.getenv("FERT_AI_ALLOWED_ORIGINS", "http://localhost:5173")
    origins = []
    for value in raw_origins.split(","):
        origin = value.strip().rstrip("/")
        if origin and origin != "*" and origin not in origins:
            origins.append(origin)
    if not origins:
        raise RuntimeError("FERT_AI_ALLOWED_ORIGINS deve conter ao menos uma origem explícita")
    return origins


def get_jwt_public_key() -> str:
    inline_key = os.getenv("SPRING_JWT_PUBLIC_KEY", SPRING_JWT_PUBLIC_KEY)
    if inline_key and inline_key.strip():
        return inline_key.replace("\\n", "\n").strip()

    configured_path = os.getenv(
        "SPRING_JWT_PUBLIC_KEY_PATH",
        SPRING_JWT_PUBLIC_KEY_PATH,
    )
    if configured_path and configured_path.strip():
        key_path = Path(configured_path).expanduser()
        return key_path.read_text(encoding="utf-8").strip()

    raise RuntimeError(
        "Configure SPRING_JWT_PUBLIC_KEY ou SPRING_JWT_PUBLIC_KEY_PATH"
    )
