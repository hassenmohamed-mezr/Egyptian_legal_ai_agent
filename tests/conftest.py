import os
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import ROOT, Settings
from app.ingestion.extract import read_pdf
from app.ingestion.parse import parse
from app.main import create_app


@pytest.fixture(scope="session")
def settings() -> Iterator[Settings]:
    """A throwaway database. Never the one in data/. TEST_DATABASE_URL tests against another server."""
    # Not tmp_path: on Windows, Python 3.13 closes that folder to the reduced rights PostgreSQL runs with.
    folder = Path(tempfile.gettempdir()) / f"lexai-tests-{uuid.uuid4().hex}"
    folder.mkdir()
    yield Settings(_env_file=None, database_url=os.environ.get("TEST_DATABASE_URL", ""), data_dir=folder)
    shutil.rmtree(folder, ignore_errors=True)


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
