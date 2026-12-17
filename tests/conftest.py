import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import ROOT, Settings
from app.ingestion.extract import read_pdf
from app.ingestion.parse import parse
from app.main import create_app


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    """A throwaway database. Never the one in data/. TEST_DATABASE_URL tests against another server."""
    return Settings(
        _env_file=None,
        database_url=os.environ.get("TEST_DATABASE_URL", ""),
        data_dir=tmp_path_factory.mktemp("data"),
    )


@pytest.fixture(scope="session")
def client(settings):
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def database(client):
    return client.app.state.database


@pytest.fixture
def session(database):
    """Everything a test writes is undone at its end."""
    with database.engine.connect() as connection:
        transaction = connection.begin()
        with Session(connection, join_transaction_mode="create_savepoint") as session:
            yield session
        transaction.rollback()


@pytest.fixture(scope="session")
def labour_lines():
    return read_pdf(ROOT / "sources" / "labour-law-2025" / "law.pdf")


@pytest.fixture(scope="session")
def labour_law(labour_lines):
    return parse(labour_lines)
