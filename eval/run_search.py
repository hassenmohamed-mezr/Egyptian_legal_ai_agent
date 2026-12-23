"""Run the search in use (app/retrieval/search.py, over the database) on the questions: is it right? How fast?

    python eval/run_search.py

run_eval.py compares ways to search. This one checks the way in use, after the law is imported and indexed.
"""

import statistics
import sys
import time
from collections import defaultdict

from run_eval import ROOT, load_questions, measure, table
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.database import Database
from app.retrieval.embedder import BgeM3
from app.retrieval.reranker import BgeReranker
from app.retrieval.search import Searcher


def timed(function, seconds: list[float]):
    def run(*arguments):
        start = time.perf_counter()
        result = function(*arguments)
        seconds.append(time.perf_counter() - start)
        return result

    return run


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    embedder, reranker = BgeM3(settings), BgeReranker(settings)
    searcher = Searcher(embedder, reranker)
    questions = load_questions()
    times: dict[str, list[float]] = defaultdict(list)
    rankings = {}

    database = Database(settings)
    try:
        database.migrate()
        with Session(database.engine) as session:
            start = time.perf_counter()
            if not searcher.search(session, "ساعات العمل", include_drafts=True):
                sys.exit("No results. Import and index the law first: see README.md")
            loading = time.perf_counter() - start

            embedder.embed = timed(embedder.embed, times["question to vector"])
            reranker.score = timed(reranker.score, times["reranker"])
            search = timed(searcher.search, times["whole search"])
            for q in questions:
                hits = search(session, q["question"], 10, None, True)
                rankings[q["id"]] = [f"{h.article.scope}:{h.article.number}{h.article.suffix}" for h in hits]
    finally:
        database.close()

    import torch

    lines = [table({"search in use": measure(rankings, questions)}), ""]
    gpu = torch.cuda.is_available()
    lines.append(f"Running on: {torch.cuda.get_device_name() if gpu else 'processor'}")
    if gpu:
        lines.append(f"Graphics memory used at most: {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")
    lines.append(f"First search, with loading the models: {loading:.1f} s\n")
    lines += ["| seconds per question | half are under | 90% are under | slowest |", "|---|---|---|---|"]
    for name, seconds in times.items():
        ninety = statistics.quantiles(seconds, n=10)[-1]
        lines.append(f"| {name} | {statistics.median(seconds):.2f} | {ninety:.2f} | {max(seconds):.2f} |")
    text = "\n".join(lines)
    print(text)
    (ROOT / "eval" / "search_results.md").write_text(f"# The search in use\n\n{text}\n", encoding="utf-8")
    print("\nSaved to eval/search_results.md")


if __name__ == "__main__":
    main()
