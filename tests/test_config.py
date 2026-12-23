import os
from pathlib import Path

import pytest

from app.config import Settings


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg"])
def test_database_url_always_uses_psycopg3(scheme):
    settings = Settings(_env_file=None, database_url=f"{scheme}://u:p@host:5432/db")
    assert settings.database_url == "postgresql+psycopg://u:p@host:5432/db"


def test_models_folder(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    Settings(_env_file=None, models_dir="").use_models_dir()
    assert "HF_HOME" not in os.environ
    monkeypatch.setenv("HF_HOME", "before")
    Settings(_env_file=None, models_dir="somewhere").use_models_dir()
    assert Path(os.environ["HF_HOME"]) == Path("somewhere")


def test_the_env_file_wins_over_the_machine(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "another project")
    file = tmp_path / ".env"
    file.write_text("GROQ_API_KEY=this project", encoding="utf-8")
    assert Settings(_env_file=file).groq_api_key.get_secret_value() == "this project"
    file.write_text("GROQ_API_KEY=", encoding="utf-8")
    assert Settings(_env_file=file).groq_api_key.get_secret_value() == "another project"
