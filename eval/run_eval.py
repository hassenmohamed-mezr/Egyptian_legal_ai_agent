"""Measure search on eval/questions.jsonl.

    python eval/run_eval.py                        keyword search only, no downloads
    python eval/run_eval.py --models all           compare the embedding models
    python eval/run_eval.py --models BAAI/bge-m3 --rerank  add the reranker to one model

Settings are chosen on the "dev" questions. The "test" questions only confirm the choice.
"""

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.ingestion.extract import read_pdf  # noqa: E402
from app.ingestion.parse import parse  # noqa: E402
from app.ingestion.relations import PENALIZES, find_relations  # noqa: E402
from app.retrieval.chunker import chunk_law  # noqa: E402
from app.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402
from app.retrieval.keyword import KeywordIndex  # noqa: E402
from app.retrieval.links import add_penalties  # noqa: E402

# Options for the question. Laws are encoded as they are, except where a model needs otherwise.
MODELS = {
    "BAAI/bge-m3": {},
    "Qwen/Qwen3-Embedding-0.6B": {
        "prompt": "Instruct: Given a question, retrieve the articles of Egyptian law that answer it\nQuery:"
    },
    "mhaseeb1604/bge-m3-law": {},
    "mohamed2811/Muffakir_Embedding": {},
}
RERANKER = "BAAI/bge-reranker-v2-m3"
RERANK_DEPTH = 20
KINDS = ("direct", "colloquial", "multi", "story")


def load_questions() -> list[dict]:
    lines = (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def by_article(scores, chunks) -> list[str]:
    """Articles, best first. An article is as good as its best piece."""
    best: dict[str, float] = {}
    for score, chunk in zip(scores, chunks, strict=True):
        name = f"{chunk.article[0]}:{chunk.article[1]}{chunk.article[2]}"
        best[name] = max(best.get(name, float("-inf")), float(score))
    return sorted(best, key=lambda name: -best[name])


def by_keywords(index, question, chunks) -> list[str]:
    """Only articles that share a word with the question. The rest would follow in the order of the law."""
    matched = [(score, chunk) for score, chunk in zip(index.scores(question), chunks, strict=True) if score]
    return by_article(*zip(*matched, strict=True)) if matched else []


def measure(rankings: dict[int, list[str]], questions: list[dict]) -> dict[str, float]:
    def recall(question, k):
        return len(set(rankings[question["id"]][:k]) & set(question["articles"])) / len(question["articles"])

    def reciprocal_rank(question):
        ranks = [i for i, name in enumerate(rankings[question["id"]][:10], 1) if name in question["articles"]]
        return 1 / ranks[0] if ranks else 0.0

    answerable = [q for q in questions if q["articles"]]
    result = {}
    for split in ("dev", "test"):
        part = [q for q in answerable if q["split"] == split]
        if not part:
            continue
        result[f"{split} R@5"] = sum(recall(q, 5) for q in part) / len(part)
        result[f"{split} R@10"] = sum(recall(q, 10) for q in part) / len(part)
        result[f"{split} MRR"] = sum(reciprocal_rank(q) for q in part) / len(part)
    for kind in KINDS:
        part = [q for q in answerable if q["kind"] == kind]
        if part:
            result[f"{kind} R@5"] = sum(recall(q, 5) for q in part) / len(part)
    return result


def table(rows: dict[str, dict[str, float]]) -> str:
    columns = list(next(iter(rows.values())))
    lines = ["| search | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(f"{r[c]:.2f}" for c in columns) + " |" for name, r in rows.items()]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="*", default=[], help="model names, or: all")
    parser.add_argument("--rerank", action="store_true")
    options = parser.parse_args()
    names = list(MODELS) if options.models == ["all"] else options.models
    if names or options.rerank:
        get_settings().use_models_dir()
        print(f"Running on the {'graphics card' if _has_gpu() else 'processor'}")

    law = parse(read_pdf(ROOT / "sources" / "labour-law-2025" / "law.pdf"))
    chunks = chunk_law(law, "قانون العمل رقم 14 لسنة 2025")
    texts = [chunk.search_text for chunk in chunks]
    questions = load_questions()
    print(f"{len(questions)} questions, {len(law.articles)} articles, {len(chunks)} pieces\n")

    index = KeywordIndex(texts)
    keyword = {q["id"]: by_keywords(index, q["question"], chunks) for q in questions}
    rows = {"keywords": measure(keyword, questions)}
    rankings = {"keywords": keyword}
    top_scores: dict[str, dict[int, float]] = {}

    for name in names:
        dense, top_scores[name] = embed_search(name, texts, chunks, questions)
        short = name.split("/")[-1]
        both = {i: reciprocal_rank_fusion([dense[i][:50], keyword[i][:50]]) for i in dense}
        for label, ranking in ((short, dense), (f"{short} + keywords", both)):
            rankings[label] = ranking
            rows[label] = measure(ranking, questions)

    if options.rerank:
        reranked, top_scores["the reranker"] = rerank(rankings, chunks, questions)
        for label, ranking in reranked.items():
            rankings[label] = ranking
            rows[label] = measure(ranking, questions)

    penalties = defaultdict(list)
    for link in find_relations(law):
        if link.kind == PENALIZES:
            source, target = (f"{scope}:{number}" for scope, number in (link.source[:2], link.article))
            penalties[target].append(source)
    asked = {q["id"]: q["question"] for q in questions}
    for label in list(rankings):
        linked = {i: add_penalties(asked[i], r, penalties) for i, r in rankings[label].items()}
        rankings[f"{label} + links"] = linked
        rows[f"{label} + links"] = measure(linked, questions)

    report = [table(rows)]
    best = max(rows, key=lambda name: (rows[name]["dev R@5"], rows[name]["dev MRR"]))
    report.append(f"\nBest on dev: **{best}**. Dev questions it misses in the first 5:\n")
    for q in questions:
        if q["split"] != "dev":
            continue  # looking at these would turn them into tuning questions
        missed = [a for a in q["articles"] if a not in rankings[best][q["id"]][:5]]
        if missed:
            found = ", ".join(rankings[best][q["id"]][:5])
            report.append(
                f"- {q['id']} ({q['kind']}) {q['question']} | missed {', '.join(missed)} | got {found}"
            )
    for name, scores in top_scores.items():
        groups = defaultdict(list)
        for q in questions:
            groups["no answer" if not q["articles"] else "has answer"].append(scores[q["id"]])
        spread = "; ".join(f"{g}: {min(v):.2f} to {max(v):.2f}" for g, v in groups.items())
        report.append(f"\nBest score from {name}: {spread}")
    text = "\n".join(report)
    print(text)
    (ROOT / "eval" / "results.md").write_text(f"# Search results\n\n{text}\n", encoding="utf-8")
    print("\nSaved to eval/results.md")


def embed_search(name, texts, chunks, questions):
    from sentence_transformers import SentenceTransformer

    print(f"{name}: loading (the first time downloads it)", flush=True)
    model = SentenceTransformer(name)
    if _has_gpu():
        model.half()
    model.max_seq_length = min(model.max_seq_length or 1024, 1024)
    start = time.time()
    batch = 8
    documents = model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=True)
    asked = model.encode(
        [q["question"] for q in questions],
        batch_size=batch,
        normalize_embeddings=True,
        **MODELS.get(name, {}),
    )
    similarity = asked @ documents.T
    print(f"{name}: {time.time() - start:.0f} s, {documents.shape[1]} dimensions\n", flush=True)
    _free(model)
    return (
        {q["id"]: by_article(similarity[i], chunks) for i, q in enumerate(questions)},
        {q["id"]: float(similarity[i].max()) for i, q in enumerate(questions)},
    )


def rerank(rankings, chunks, questions):
    from sentence_transformers import CrossEncoder

    print(f"{RERANKER}: loading (the first time downloads it)", flush=True)
    model = CrossEncoder(RERANKER, max_length=1024)
    if _has_gpu():
        model.model.half()
    pieces = defaultdict(list)
    for chunk in chunks:
        pieces[f"{chunk.article[0]}:{chunk.article[1]}{chunk.article[2]}"].append(chunk.search_text)

    # Score each question and piece once, even when several searches found it.
    pairs = sorted(
        {(q["id"], a) for r in rankings.values() for q in questions for a in r[q["id"]][:RERANK_DEPTH]}
    )
    text_of = {q["id"]: q["question"] for q in questions}
    flat = [(i, a, piece) for i, a in pairs for piece in pieces[a]]
    start = time.time()
    scores = model.predict(
        [(text_of[i], piece) for i, _, piece in flat], batch_size=8, show_progress_bar=True
    )
    best: dict[tuple[int, str], float] = {}
    for (i, a, _), score in zip(flat, scores, strict=True):
        best[i, a] = max(best.get((i, a), float("-inf")), float(score))
    print(f"{RERANKER}: {time.time() - start:.0f} s for {len(flat)} pairs\n", flush=True)
    _free(model)
    reranked = {
        f"{label} + rerank": {
            i: sorted(r[:RERANK_DEPTH], key=lambda a, i=i: -best.get((i, a), 0)) + r[RERANK_DEPTH:]
            for i, r in ranking.items()
        }
        for label, ranking in rankings.items()
    }
    return reranked, {
        q["id"]: max((s for (i, _), s in best.items() if i == q["id"]), default=0.0) for q in questions
    }


def _has_gpu() -> bool:
    import torch

    return torch.cuda.is_available()


def _free(model) -> None:
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
