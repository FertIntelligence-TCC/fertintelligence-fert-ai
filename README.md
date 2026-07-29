# FertIntelligence Fert AI

Microserviço de IA agronômica do projeto FertIntelligence.

## Objetivo

Assistente técnico conversacional baseado em RAG para responder perguntas sobre fertilidade do solo, interpretação de análise de solo, calagem, gessagem, adubação e recomendação de fertilizantes.

## Stack atual

- Python
- FastAPI
- DeepSeek API
- FAISS
- PyPDF
- NumPy
- LangGraph
- JWT RS256

## Rodando localmente

1. Crie o arquivo `.env` com as variáveis da DeepSeek.
2. Instale as dependências com `pip install -r requirements.txt`.
3. Gere o índice RAG com `python -m app.rag.ingest`.
4. Suba o servidor com `uvicorn main:app --reload --host 0.0.0.0 --port 8001`.

## Endpoints

- `GET /health`
- `GET /api/ai/health`
- `POST /api/ai/chat` (JWT obrigatório)

## Variáveis de ambiente

- `DEEPSEEK_API_KEY`
- `DEEPSEEK_BASE_URL`
- `DEEPSEEK_MODEL`
- `SPRING_JWT_PUBLIC_KEY` ou `SPRING_JWT_PUBLIC_KEY_PATH`
- `SPRING_JWT_ISSUER`
- `FERT_AI_ALLOWED_ORIGINS`
- `FERT_AI_SESSION_TTL_MINUTES`
- `FERT_AI_MAX_SESSIONS`
- `FERT_AI_MAX_MESSAGES_PER_SESSION`
- `FERT_AI_MAX_QUESTION_CHARS`
- `FERT_AI_MAX_CONTEXT_CHARS`

## Observação

Este MVP usa embeddings lexicais locais com hashing + FAISS para evitar dependências pesadas como Torch, Transformers, Sentence Transformers e CUDA.

O histórico do chat permanece apenas em memória e expira. Reiniciar o serviço encerra
as sessões. O conteúdo de recomendação recebido pelo chat é fornecido pelo cliente e
não deve ser tratado como documento autenticado ou imutável.
