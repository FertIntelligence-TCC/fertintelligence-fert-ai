import logging

from openai import OpenAI

from app.core import config
from app.llm.retry import call_with_retry
from app.rag.retriever import retrieve_sources


logger = logging.getLogger(__name__)


def _create_client() -> OpenAI:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("A chave do provedor de IA não está configurada.")
    return OpenAI(
        api_key=config.GEMINI_API_KEY,
        base_url=config.GEMINI_BASE_URL,
        timeout=12.0,
        max_retries=0,
    )


def complete_prompt(prompt: str) -> str:
    client = _create_client()
    response = call_with_retry(
        lambda: client.chat.completions.create(
            model=config.GEMINI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Você é um assistente agronômico técnico e rigoroso com as fontes.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.2,
        ),
        logger=logger,
    )
    return response.choices[0].message.content or ""


def _build_context(sources: list[dict]) -> str:
    blocks = []

    for i, source in enumerate(sources, start=1):
        blocks.append(
            f"""[FONTE {i}]
Arquivo: {source.get("source")}
Página: {source.get("page")}

{source.get("preview")}
"""
        )

    return "\n".join(blocks)


def ask_agent(question: str) -> dict:
    sources = retrieve_sources(question, top_k=5)
    context = _build_context(sources)

    prompt = f"""
Você é o FertIntelligence AI, um assistente técnico especializado em fertilidade do solo, calagem, gessagem, adubação e interpretação de análise de solo.

Responda à pergunta usando SOMENTE as fontes fornecidas abaixo.

Regras obrigatórias:
- Não invente informações.
- Não cite documentos que não estejam nas fontes.
- Ao fazer uma afirmação técnica relevante, cite a fonte no formato [1], [2], [3].
- Se as fontes não forem suficienteses, diga claramente que os documentos recuperados não são suficientes para responder com segurança.
- Responda em português brasileiro.

FONTES:
{context}

PERGUNTA:
{question}
"""

    answer = complete_prompt(prompt)

    citations = [
        {
            "id": i,
            "source": source.get("source"),
            "page": source.get("page"),
            "score": source.get("score"),
        }
        for i, source in enumerate(sources, start=1)
    ]

    return {
        "answer": answer,
        "citations": citations,
    }


def get_agent(question: str) -> dict:
    return ask_agent(question)
