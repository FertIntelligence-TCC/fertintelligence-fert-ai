# FertIntelligence Fert AI

Microserviço de IA agronômica do projeto FertIntelligence.

## Objetivo

Assistente técnico conversacional baseado em RAG para responder perguntas sobre fertilidade do solo, interpretação de análise de solo, calagem, gessagem, adubação e recomendação de fertilizantes.

## Stack atual

- Python
- FastAPI
- Gemini ou DeepSeek pela camada OpenAI-compatible
- FAISS
- PyPDF
- NumPy
- LangGraph
- JWT RS256

## Rodando localmente

1. Crie o arquivo `.env`, escolha `LLM_PROVIDER=gemini` ou
   `LLM_PROVIDER=deepseek` e configure a chave correspondente. A chave deve
   existir somente neste serviço.
2. Instale as dependências com `pip install -r requirements.txt`.
3. Gere o índice RAG com `python -m app.rag.ingest`.
4. Suba o servidor com `uvicorn main:app --reload --host 0.0.0.0 --port 8001`.

## Endpoints

- `GET /health`
- `GET /api/ai/health`
- `POST /api/ai/chat` (JWT obrigatório)

## Variáveis de ambiente

- `LLM_PROVIDER` (`gemini` por padrão; aceita `gemini` ou `deepseek`)
- `LLM_MODEL` (sobrescrita opcional do modelo do provedor selecionado)
- `OPENAI_API_KEY` (fallback opcional para a chave do provedor selecionado)
- `OPENAI_BASE_URL` (sobrescrita opcional da URL OpenAI-compatible)
- `GEMINI_API_KEY`
- `GEMINI_MODEL` (padrão `gemini-3.5-flash`)
- `GEMINI_BASE_URL` (padrão
  `https://generativelanguage.googleapis.com/v1beta/openai/`)
- `DEEPSEEK_API_KEY`
- `DEEPSEEK_MODEL` (padrão `deepseek-chat`)
- `DEEPSEEK_BASE_URL` (padrão `https://api.deepseek.com`)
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
- `DEEPSEEK_API_KEY`;
- `SPRING_JWT_PUBLIC_KEY`, com a chave pública correspondente à chave privada
  RS256 usada pelo backend principal.

O issuer (`SPRING_JWT_ISSUER`) também deve coincidir com o backend. A configuração
de CORS aceita origens explícitas separadas por vírgulas.

As chaves dos provedores são segredos exclusivos do serviço Fert-AI. Não as
configure no frontend ou no backend. A chave específica do provedor tem
precedência sobre `OPENAI_API_KEY`; `LLM_MODEL` e `OPENAI_BASE_URL`, quando
definidas, sobrescrevem o modelo e a URL específicos. Limites de requisições e
tokens dependem do provedor e do plano. O chat converte falhas do modelo em
indisponibilidade temporária e a revisão narrativa preserva o laudo original.

## Rollback do provedor

Para alternar sem mudar o código, configure `LLM_PROVIDER=deepseek` e
`DEEPSEEK_API_KEY`, ou `LLM_PROVIDER=gemini` e `GEMINI_API_KEY`, e reinicie o
serviço. Como rollback, restaure o valor anterior de `LLM_PROVIDER` e faça novo
deploy. Remova credenciais obsoletas somente depois de validar a troca.

Testes rápidos:

```bash
curl http://localhost:8001/health
curl -X POST http://localhost:8001/api/ai/chat \
  -H 'Authorization: Bearer <TOKEN>' \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"00000000-0000-0000-0000-000000000000","question":"Olá"}'
pytest
```
