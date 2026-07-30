# FertIntelligence Fert AI

Microserviço de IA agronômica do projeto FertIntelligence.

## Objetivo

Assistente técnico conversacional baseado em RAG para responder perguntas sobre fertilidade do solo, interpretação de análise de solo, calagem, gessagem, adubação e recomendação de fertilizantes.

## Stack atual

- Python
- FastAPI
- Gemini API pela camada OpenAI-compatible
- FAISS
- PyPDF
- NumPy
- LangGraph
- JWT RS256

## Rodando localmente

1. Crie o arquivo `.env` com `GEMINI_API_KEY`, `GEMINI_MODEL` e, se
   necessário, `GEMINI_BASE_URL`. A chave deve existir somente neste serviço.
2. Instale as dependências com `pip install -r requirements.txt`.
3. Gere o índice RAG com `python -m app.rag.ingest`.
4. Suba o servidor com `uvicorn main:app --reload --host 0.0.0.0 --port 8001`.

## Endpoints

- `GET /health`
- `GET /api/ai/health`
- `POST /api/ai/chat` (JWT obrigatório)

## Variáveis de ambiente

- `GEMINI_API_KEY`
- `GEMINI_MODEL` (padrão `gemini-3.5-flash`)
- `GEMINI_BASE_URL` (padrão
  `https://generativelanguage.googleapis.com/v1beta/openai/`)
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

## Render

O `render.yaml` cria o Web Service `fertintelligence-fert-ai`. No fluxo
**New + > Blueprint**, conecte este repositório e a branch `m-fertilization`.
Preencha manualmente as variáveis `sync: false`:

- `GEMINI_API_KEY`;
- `SPRING_JWT_PUBLIC_KEY`, com a chave pública correspondente à chave privada
  RS256 usada pelo backend principal.

O issuer (`SPRING_JWT_ISSUER`) também deve coincidir com o backend. A configuração
de CORS aceita origens explícitas separadas por vírgulas.

A chave Gemini é um segredo exclusivo do serviço Fert-AI. Não a configure no
frontend ou no backend. Limites de requisições e tokens dependem do projeto e
do tier no Google AI Studio; ao excedê-los, o provedor pode responder com
HTTP 429. O chat converte falhas do modelo em indisponibilidade temporária e a
revisão narrativa preserva o laudo original.

## Rollback do provedor

Para um rollback emergencial, restaure uma revisão anterior do serviço e suas
variáveis de ambiente correspondentes. Não mantenha dois provedores ativos na
mesma revisão e remova credenciais obsoletas somente depois de validar a nova
versão.

Testes rápidos:

```bash
curl http://localhost:8001/health
curl -X POST http://localhost:8001/api/ai/chat \
  -H 'Authorization: Bearer <TOKEN>' \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"00000000-0000-0000-0000-000000000000","question":"Olá"}'
pytest
```
