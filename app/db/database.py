"""Owns the database: the local PostgreSQL server (when used), the engine and the migrations."""

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text

from app.config import ROOT, Settings


class Database:
    def __init__(self, settings: Settings):
        self._server = None
        url = settings.database_url
        if not url:
            import pixeltable_pgserver

            pgdata = settings.data_dir.resolve() / "postgres"
            pgdata.parent.mkdir(parents=True, exist_ok=True)
            self._server = pixeltable_pgserver.get_server(pgdata)
            url = self._server.get_uri(driver="psycopg")
        self.engine: Engine = create_engine(url, pool_pre_ping=True)

    def migrate(self) -> None:
        """Bring the schema to the latest version."""
        config = Config()
        config.set_main_option("script_location", str(ROOT / "migrations").replace("%", "%%"))
        with self.engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")

    def status(self) -> dict[str, str]:
        with self.engine.connect() as connection:
            return {
                "postgres": connection.scalar(text("SHOW server_version")),
                "pgvector": connection.scalar(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                ),
                "schema": connection.scalar(text("SELECT version_num FROM alembic_version")),
            }

    def close(self) -> None:
        self.engine.dispose()
        if self._server is not None:
            self._server.cleanup()
            self._server = None
