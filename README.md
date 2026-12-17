# Lex AI: Egyptian legal assistant

An Arabic assistant that answers questions about Egyptian law and cites the articles it used.

> **Being rebuilt.** This branch has the foundation only: settings, database, migrations, health check and tests.
> It does not answer questions yet. The previous version is kept under the tag `v0-legacy`.

## Run

You need Python 3.10 or newer. PostgreSQL and pgvector come with the Python packages, so there is nothing else to install.

**Windows:** double-click `start.bat`.

**Any system:**

```bash
pip install -e ".[dev]"
python -m app
```

Then open <http://127.0.0.1:8000/health>. The database files are created in `data/postgres`.

To use another PostgreSQL server (it needs pgvector), copy `.env.example` to `.env` and set `DATABASE_URL`.

## Test

```bash
pytest
```

The tests use a temporary database and never touch `data/`.

## Structure

| Path | What it does |
|---|---|
| `app/config.py` | Settings from `.env` |
| `app/db/database.py` | Local PostgreSQL server, connection, migrations |
| `app/main.py` | FastAPI application and `/health` |
| `migrations/` | Database schema, one file per change |
| `tests/` | Automatic tests, also run on GitHub for Windows and Linux |

## Roadmap

0. Foundation (this branch)
1. Law data: import, clean, split into articles, check, link
2. Search, measured on a fixed set of questions
3. Answers with verified citations, through Groq
4. Accounts, and the admin screen for adding laws
5. Screens for the public
6. Tools for lawyers
7. More laws
8. Optional local model
