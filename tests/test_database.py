from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import text

from app.db.models import Base


def test_migrations_can_run_again(database):
    before = database.status()
    database.migrate()
    assert database.status() == before


def test_arabic_text_survives_a_round_trip(database):
    article = "لصاحب العمل أن يوقف العامل عن عمله مؤقتًا"
    with database.engine.connect() as connection:
        assert connection.scalar(text("SHOW server_encoding")) == "UTF8"
        assert connection.scalar(text("SELECT CAST(:t AS text)"), {"t": article}) == article


def test_vector_search_works(database):
    nearest = text(
        "SELECT name FROM (VALUES ('near', '[1,0,0]'::vector), ('far', '[0,1,0]'::vector)) AS v(name, e) "
        "ORDER BY e <=> '[0.9,0.1,0]'::vector LIMIT 1"
    )
    with database.engine.connect() as connection:
        assert connection.scalar(nearest) == "near"


def test_migrations_match_the_models(database):
    with database.engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
