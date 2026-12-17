"""Settings, read from environment variables or .env."""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        """.env wins over the machine's variables: a GROQ_API_KEY set for another project must not be used."""
        return init_settings, dotenv_settings, env_settings, file_secret_settings

    database_url: str = ""  # empty = run a local PostgreSQL inside data_dir
    data_dir: Path = ROOT / "data"
    models_dir: Path | None = None  # where downloaded models are kept; empty = the Hugging Face default
    groq_api_key: SecretStr | None = None
    groq_small_model: str = "openai/gpt-oss-20b"  # rewords questions before the search
    host: str = "127.0.0.1"
    port: int = 8000

    @field_validator("models_dir", "groq_api_key", mode="before")
    @classmethod
    def empty_is_default(cls, value):
        return value or None

    def use_models_dir(self) -> None:
        """Call before importing a Hugging Face library: they read the folder once, when imported."""
        if self.models_dir:
            os.environ["HF_HOME"] = str(self.models_dir)

    @field_validator("database_url")
    @classmethod
    def use_psycopg3(cls, url: str) -> str:
        """Hosting providers give postgres:// or postgresql://; SQLAlchemy needs the driver name."""
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()
