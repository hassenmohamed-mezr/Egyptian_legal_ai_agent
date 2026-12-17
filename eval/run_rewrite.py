"""Does rewording the question in formal Arabic improve the search?

    python eval/run_rewrite.py                    the dev questions, to choose
    python eval/run_rewrite.py --questions test   once, to confirm the choice

Needs the law in the database, and GROQ_API_KEY in .env. Groq allows about 100 free requests a day for each
model, so every answer is kept in eval/rewrites.json and asked for again only when the instructions change.
"""

import argparse
import hashlib
import json
import sys

from run_eval import ROOT, load_questions, measure, table
from sqlalchemy.orm import Session

from app.answering.understand import INSTRUCTIONS, SCHEMA, Issue, understand
from app.config import get_settings
from app.db.database import Database
from app.llm.base import LLMError
from app.llm.groq import Groq
from app.retrieval.embedder import BgeM3
from app.retrieval.reranker import BgeReranker
from app.retrieval.search import Searcher

SAVED = ROOT / "eval" / "rewrites.json"

# What is searched for: the original question, the formal questions, the sentences in the style of a law.
WAYS = {
    "original": lambda q, issues: [q],
    "formal": lambda q, issues: [i.question for i in issues],
    "law style": lambda q, issues: [i.provision for i in issues],
    "original + formal": lambda q, issues: [q, *(i.question for i in issues)],
    "original + law style": lambda q, issues: [q, *(i.provision for i in issues)],
    "all three": lambda q, issues: [q, *(text for i in issues for text in (i.question, i.provision))],
}


class Remember:
    """The same texts come back in several ways of searching: compute each one once."""

    def __init__(self, embedder, reranker):
        self.name = embedder.name
        self._embedder, self._reranker = embedder, reranker
        self._vectors, self._scores = {}, {}

    def embed(self, texts):
        for text in texts:
            if text not in self._vectors:
                self._vectors[text] = self._embedder.embed([text])[0]
        return [self._vectors[text] for text in texts]

    def score(self, question, texts):
        new = [text for text in texts if (question, text) not in self._scores]
        for text, score in zip(new, self._reranker.score(question, new), strict=True):
            self._scores[question, text] = score
        return [self._scores[question, text] for text in texts]


def reword(llm, questions) -> dict[int, list[Issue]]:
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    version = hashlib.sha256((INSTRUCTIONS + json.dumps(SCHEMA)).encode()).hexdigest()[:12]
    result = {}
    for number, q in enumerate(questions, 1):
        key = f"{llm.model} {version} {q['question']}"
        if key not in saved:
            print(f"\rAsking Groq: {number}/{len(questions)}", end="", flush=True)
            try:
                issues = understand(llm, q["question"])
            except LLMError as error:
                sys.exit(f"\n{error}\nWhat was answered is kept. Run the same command later to continue.")
            saved[key] = [[i.question, i.provision] for i in issues]
            SAVED.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        result[q["id"]] = [Issue(*texts) for texts in saved[key]]
    print(f"\n{llm.tokens_used} tokens used now\n")
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--questions", choices=("dev", "test"), default="dev")
    options = parser.parse_args()
    settings = get_settings()
    if settings.groq_api_key is None:
        sys.exit("Put GROQ_API_KEY in .env first.")

    questions = [q for q in load_questions() if q["split"] == options.questions and q["articles"]]
    issues = reword(Groq(settings.groq_api_key, settings.groq_small_model, max_wait=90), questions)

    models = Remember(BgeM3(settings), BgeReranker(settings))
    rankings, rows = {}, {}
    database = Database(settings)
    try:
        database.migrate()
        with Session(database.engine) as session:
            for keywords in (False, True):
                searcher = Searcher(models, models, use_keywords=keywords)
                for way, wordings in WAYS.items():
                    label = way + (" | with keywords" if keywords else "")
                    print(f"Searching: {label}", flush=True)
                    ranking = {}
                    for q in questions:
                        first, *rest = wordings(q["question"], issues[q["id"]]) or [q["question"]]
                        hits = searcher.search(session, first, limit=10, include_drafts=True, rewrites=rest)
                        ranking[q["id"]] = [
                            f"{h.article.scope}:{h.article.number}{h.article.suffix}" for h in hits
                        ]
                    rankings[label] = ranking
                    rows[label.replace(" | ", ", ")] = measure(ranking, questions)
    finally:
        database.close()
    if not any(rankings["original"].values()):
        sys.exit("No results. Import and index the law first: see README.md")

    lines = [f"{len(questions)} questions, reworded by {settings.groq_small_model}\n", table(rows)]
    if options.questions == "dev":  # reading the test questions would turn them into tuning questions
        lines.append(
            "\nWhere the right article stands, before and after (original, then original + formal):\n"
        )
        for q in questions:
            before, after = (
                [r[q["id"]].index(a) + 1 if a in r[q["id"]] else "-" for a in q["articles"]]
                for r in (rankings["original"], rankings["original + formal"])
            )
            lines.append(f"- {q['id']} {q['question']} | {', '.join(q['articles'])}: {before} > {after}")
            lines += [f"  - {i.question} / {i.provision}" for i in issues[q["id"]]]
    text = "\n".join(lines)
    print(f"\n{table(rows)}")
    path = ROOT / "eval" / f"rewrite_results_{options.questions}.md"
    path.write_text(f"# Rewording the question, {options.questions}\n\n{text}\n", encoding="utf-8")
    print(f"\nSaved to eval/{path.name}")


if __name__ == "__main__":
    main()
