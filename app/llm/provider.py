from dataclasses import dataclass

from openai import OpenAI

from app.core import config


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    api_key: str
    base_url: str
    model: str

    def create_client(self) -> OpenAI:
        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=12.0,
            max_retries=0,
        )


def get_provider_config() -> ProviderConfig:
    provider = config.LLM_PROVIDER
    if provider == "deepseek":
        api_key = config.DEEPSEEK_API_KEY or config.OPENAI_API_KEY
        base_url = config.OPENAI_BASE_URL or config.DEEPSEEK_BASE_URL
        model = config.LLM_MODEL or config.DEEPSEEK_MODEL
    elif provider == "gemini":
        api_key = config.GEMINI_API_KEY or config.OPENAI_API_KEY
        base_url = config.OPENAI_BASE_URL or config.GEMINI_BASE_URL
        model = config.LLM_MODEL or config.GEMINI_MODEL
    else:
        raise RuntimeError(
            "LLM_PROVIDER deve ser 'deepseek' ou 'gemini'."
        )

    if not api_key:
        raise RuntimeError(
            f"A chave do provedor de IA '{provider}' não está configurada."
        )

    return ProviderConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
    )
