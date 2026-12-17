# Lex AI: Egyptian legal assistant

An Arabic assistant that answers questions about Egyptian law and cites the articles it used.

> **Being rebuilt.** This branch reads laws from their official PDF into a structured, linked database, and
> measures search on it. It can reword a question in formal Arabic through Groq, but does not answer yet. The previous version is kept under the tag `v0-legacy`.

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
Do this on Linux servers: the bundled pgvector for Linux uses AVX-512 instructions that many processors lack.

## Laws

Each law has a folder in `sources/` with the official `law.pdf` and a `law.json` that describes it.

```bash
python -m app.cli import sources/labour-law-2025   # read, check and save as a draft
python -m app.cli show 14 2025 145                 # an article, its place in the law and its links
python -m app.cli publish 14 2025
python -m app.cli index 14 2025                    # prepare for search, needs: pip install -e ".[search]"
python -m app.cli search "المدير خصم مني أسبوع كامل عشان غلطة واحدة، ينفع؟"
```

On Windows, after running `start.bat` once, write `.venv\Scripts\python` instead of `python`.

Importing stops if an article is missing, repeated, empty or merged into another one. It saves nothing in that case.

| Labour Law No. 14 of 2025 | |
|---|---|
| Articles | 298, and 13 of the promulgating law |
| Headings | 40 (books, parts, chapters, sections) |
| Links found in the text | 236: 122 penalties, 112 references, 2 repeals |

The law comes from the Official Gazette, issue 18 (supplement), 3 May 2025, through
[Manshurat](https://manshurat.org/en/node/76603).

Add `--rewrite` to the search to reword the question in formal Arabic first. This needs a
[Groq key](https://console.groq.com/keys) in `.env` as `GROQ_API_KEY`, and sends the question to Groq after
hiding ID, phone and account numbers and emails. Names are not hidden.

## Measure search

`eval/questions.jsonl` has 86 questions with the articles that answer them: 20 direct, 40 in Egyptian Arabic,
6 longer stories in Egyptian Arabic, 10 that need two articles, and 10 that the law does not answer. They were written from the text of the law and
**have not been reviewed by a legal professional**.

These results are from the first 60 questions:

| First 5 results contain the right articles | dev | test | Egyptian Arabic |
|---|---|---|---|
| Keywords | 70% | 70% | 40% |
| `BAAI/bge-m3` | 92% | 82% | 80% |
| `BAAI/bge-m3` with penalty links | 96% | 86% | 80% |
| `bge-m3` and keywords, ordered by `BAAI/bge-reranker-v2-m3`, with penalty links | 98% | 86% | 85% |

Treat differences of one or two questions as noise.

Rewording the question in formal Arabic, on the 38 dev questions of the full set (`bge-m3`, the reranker and
penalty links, without keywords, which did not help):

| Search with | First 5 | First 10 | MRR | Egyptian Arabic, first 5 |
|---|---|---|---|---|
| The question as asked | 87% | 87% | 0.79 | 85% |
| **The question and its formal wording (in use)** | **95%** | **96%** | **0.91** | **95%** |

`gpt-oss-20b` rewords. `gpt-oss-120b` was not better (92%, 99%, 0.87, 95%). Not confirmed on the test questions yet.

```bash
python eval/run_eval.py                  # keyword search only
pip install -e ".[search]"
python eval/run_eval.py --models all     # compare embedding models, downloads about 6 GB the first time
python eval/run_eval.py --models BAAI/bge-m3 --rerank
python eval/run_search.py                # the search in use, over the database: results and speed
python eval/run_rewrite.py               # does rewording the question help? Uses Groq
```

To keep the models on another drive, set `MODELS_DIR` in `.env`. On Windows, to use an NVIDIA graphics card,
install PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cu130`.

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
| `app/db/models.py` | Tables: laws, their tree, article versions, links |
| `app/ingestion/` | PDF to lines, to articles, then checks and links |
| `app/laws/` | Save, publish and read laws |
| `app/retrieval/` | Arabic preparation, splitting, search by meaning, reranking, penalty links |
| `app/llm/` | Language models: the Groq client, hiding personal data |
| `app/answering/` | Reword the question |
| `app/cli.py` | Commands |
| `eval/` | Questions and the search comparison |
| `migrations/` | Database schema, one file per change |
| `tests/` | Automatic tests, also run on GitHub for Windows and Linux |

## Roadmap

0. Foundation (done)
1. Law data: import, split into articles, check, link (done)
2. Search, measured on a fixed set of questions (done)
3. Answers with verified citations, through Groq
4. Accounts, and the admin screen for adding laws
5. Screens for the public
6. Tools for lawyers
7. More laws
8. Optional local model
