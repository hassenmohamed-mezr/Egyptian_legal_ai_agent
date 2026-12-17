"""FastAPI application."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings, get_settings
from app.db.database import Database

logger = logging.getLogger("lexai")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database = Database(settings)
        try:
            database.migrate()
            app.state.database = database
            yield
        finally:
            database.close()

    app = FastAPI(title="Lex AI", description="Egyptian legal assistant", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        try:
            return {"status": "ok", "database": request.app.state.database.status()}
        except SQLAlchemyError:
            logger.exception("Health check: the database did not answer")
            return JSONResponse({"status": "error", "database": "unavailable"}, status_code=503)

    return app
