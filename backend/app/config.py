from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    app_name: str = "Aura"
    app_version: str = "1.0.0"
    debug: bool = False
    demo_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices("AURA_DEMO_MODE", "DEMO_MODE"),
        description="When true, skip model loading and return deterministic mock responses. Useful for local UI development.",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins. Use '*' for development.",
    )

    # Model
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    # Quantization: 4bit (bitsandbytes NF4), 8bit, or none
    quantization: Literal["4bit", "8bit", "none"] = "4bit"
    device: str = "auto"  # "auto", "cuda", "cpu"
    torch_dtype: str = "auto"  # "auto", "float16", "bfloat16", "float32"
    max_model_length: int = 4096

    # Generation defaults
    default_max_new_tokens: int = 512
    default_temperature: float = 0.7
    default_top_p: float = 0.9
    default_top_k: int = 50
    default_repetition_penalty: float = 1.05

    # Conversation
    max_history_turns: int = 20
    max_session_count: int = 1000
    session_ttl_seconds: int = 60 * 60 * 6  # 6 hours

    # Prompting
    system_prompt: str = (
        "You are Aura, a helpful, concise, and honest AI assistant. "
        "Answer clearly and directly. If you are unsure, say so. "
        "Follow the user's instructions carefully and stay on topic."
    )

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
