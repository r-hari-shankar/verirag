"""Runtime configuration.

The LLM provider is auto-detected from whichever API key is present, so
the same image runs against Anthropic, OpenAI, or Groq (free tier) by
setting a single environment variable.
"""

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""

    # Override auto-detection, e.g. "anthropic:claude-haiku-4-5-20251001"
    llm_model: str = ""

    chroma_dir: str = os.path.join(os.path.dirname(__file__), "..", ".chroma")
    cors_origins: str = "*"

    def detect_model(self) -> tuple[str, str] | None:
        """Return (provider, model) for the first configured provider."""
        if self.llm_model and ":" in self.llm_model:
            provider, model = self.llm_model.split(":", 1)
            return provider, model
        if self.anthropic_api_key:
            return "anthropic", "claude-haiku-4-5-20251001"
        if self.groq_api_key:
            return "groq", "llama-3.3-70b-versatile"
        if self.openai_api_key:
            return "openai", "gpt-4o-mini"
        return None


settings = Settings()


def create_llm():
    """Instantiate the chat model, or None when no key is configured."""
    detected = settings.detect_model()
    if not detected:
        return None
    provider, model = detected
    # Keys loaded from .env live on the settings object; provider SDKs read
    # os.environ, so export them before instantiating the client.
    for env_name, value in (("ANTHROPIC_API_KEY", settings.anthropic_api_key),
                            ("GROQ_API_KEY", settings.groq_api_key),
                            ("OPENAI_API_KEY", settings.openai_api_key)):
        if value:
            os.environ.setdefault(env_name, value)
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, model_provider=provider, temperature=0)
