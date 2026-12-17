import os

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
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
