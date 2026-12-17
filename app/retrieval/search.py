"""Find the articles that answer a question."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session

from app.db.models import ArticleVersion, Chunk, Embedding, Law, LawNode, Relation
from app.ingestion.parse import MAIN
from app.ingestion.relations import PENALIZES
from app.retrieval.arabic import normalize
from app.retrieval.embedder import Embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword import KeywordIndex
from app.retrieval.links import add_penalties, asks_for_penalty
from app.retrieval.reranker import Reranker

_ARTICLE = re.compile(r"\b(?:ال|لل|بال|وال)?ماده\s*(?:رقم\s*)?\(?\s*(\d+)")
_LAW = re.compile(r"قانون\D{0,40}?(\d+)\s*(?:لسنه|/)\s*(\d{4})")


# As measured by eval/run_eval.py.
CANDIDATES = 50  # articles taken from each of the two searches
RERANK_DEPTH = 20  # articles the reranker reads


@dataclass(frozen=True)
class Hit:
    law: Law
    article: LawNode
    version: ArticleVersion
    found_by: str  # "number", "search" or "link"
    score: float | None  # from the reranker, 0 to 1. Empty for an article it did not read


class Searcher:
    """Search by meaning and by keywords, let the reranker order the result, then add penalties."""

    def __init__(self, embedder: Embedder, reranker: Reranker, use_keywords: bool = True):
        self.embedder = embedder
        self.reranker = reranker
        self.use_keywords = use_keywords
        self._keywords: tuple[list[int], KeywordIndex] | None = None

    def search(
        self,
        session: Session,
        question: str,
        limit: int = 5,
        day: date | None = None,
        include_drafts: bool = False,
        rewrites: Sequence[str] = (),
    ) -> list[Hit]:
        """Articles in force on a day (today by default), best first.

        rewrites: other wordings of the question. Each one searches too, and an article keeps its best score.
        """
        day = day or date.today()
        available = [
            ArticleVersion.valid_from <= day,
            or_(ArticleVersion.valid_to.is_(None), ArticleVersion.valid_to > day),
            *([] if include_drafts else [Law.status == "published"]),
        ]
        named = _named_in(session, question, available)
        scores: dict[int, float] = {}
        for wording in dict.fromkeys([question, *rewrites]):
            for article, score in self._scores(session, wording, available).items():
                scores[article] = max(score, scores.get(article, score))

        ranking = list(dict.fromkeys([*named, *sorted(scores, key=lambda id_: -scores[id_])]))
        penalties = _penalties(session, question, ranking[:2])
        linked = add_penalties(question, ranking, penalties)[:limit]
        by_link = {article for sources in penalties.values() for article in sources}

        rows = session.execute(
            select(Law, LawNode, ArticleVersion)
            .join(LawNode, LawNode.law_id == Law.id)
            .join(ArticleVersion, ArticleVersion.article_id == LawNode.id)
            .where(LawNode.id.in_(linked), *available)
        )
        found = {article.id: (law, article, version) for law, article, version in rows}
        return [
            Hit(
                *found[id_],
                found_by="number" if id_ in named else "link" if id_ in by_link else "search",
                score=scores.get(id_),
            )
            for id_ in linked
            if id_ in found
        ]

    def _scores(self, session: Session, question: str, available: list) -> dict[int, float]:
        rankings = [_by_meaning(session, self.embedder, question, available)]
        if self.use_keywords:
            rankings.append(self._by_keywords(session, question, available))
        candidates = reciprocal_rank_fusion(rankings)[:RERANK_DEPTH]
        return self._rerank(session, question, candidates, available)

    def _by_keywords(self, session: Session, question: str, available: list) -> list[int]:
        pieces = session.execute(_pieces(Chunk.id, LawNode.id).where(*available).order_by(Chunk.id)).all()
        ids = [piece for piece, _ in pieces]
        # A piece never changes: indexing a law again makes new ones. So the same ids mean the same texts.
        if self._keywords is None or self._keywords[0] != ids:
            texts = session.scalars(_pieces(_SEARCH_TEXT).where(*available).order_by(Chunk.id)).all()
            self._keywords = (ids, KeywordIndex(list(texts)))
        scores = self._keywords[1].scores(question)
        best = _best((article, score) for (_, article), score in zip(pieces, scores, strict=True) if score)
        return sorted(best, key=lambda id_: -best[id_])[:CANDIDATES]

    def _rerank(
        self, session: Session, question: str, articles: list[int], available: list
    ) -> dict[int, float]:
        pieces = session.execute(
            _pieces(LawNode.id, _SEARCH_TEXT).where(LawNode.id.in_(articles), *available).order_by(Chunk.id)
        ).all()
        scores = self.reranker.score(question, [text for _, text in pieces])
        return _best((article, score) for (article, _), score in zip(pieces, scores, strict=True))


_SEARCH_TEXT = Chunk.context + "\n" + Chunk.text


def _pieces(*columns) -> Select:
    return (
        select(*columns)
        .select_from(Chunk)
        .join(ArticleVersion, ArticleVersion.id == Chunk.version_id)
        .join(LawNode, LawNode.id == ArticleVersion.article_id)
        .join(Law, Law.id == LawNode.law_id)
    )


def _best(scores: Iterable[tuple[int, float]]) -> dict[int, float]:
    """An article is as good as its best piece."""
    best: dict[int, float] = {}
    for article, score in scores:
        best[article] = max(best.get(article, score), score)
    return best


def _named_in(session: Session, question: str, available: list) -> list[int]:
    """Articles the question names by number. If it names no law, every law is tried."""
    text = normalize(question)
    numbers = [int(n) for n in _ARTICLE.findall(text)]
    if not numbers:
        return []
    query = (
        select(LawNode.id)
        .join(Law, Law.id == LawNode.law_id)
        .join(ArticleVersion, ArticleVersion.article_id == LawNode.id)
        .where(LawNode.kind == "article", LawNode.scope == MAIN, LawNode.number.in_(numbers), *available)
        .order_by(LawNode.number)
    )
    if law := _LAW.search(text):
        query = query.where(Law.number == int(law.group(1)), Law.year == int(law.group(2)))
    return list(session.scalars(query))


def _by_meaning(session: Session, embedder: Embedder, question: str, available: list) -> list[int]:
    distance = func.min(Embedding.vector.cosine_distance(embedder.embed([question])[0]))
    return list(
        session.scalars(
            _pieces(LawNode.id)
            .join(Embedding, Embedding.chunk_id == Chunk.id)
            .where(Embedding.model == embedder.name, *available)
            .group_by(LawNode.id)
            .order_by(distance, LawNode.id)
            .limit(CANDIDATES)
        )
    )


def _penalties(session: Session, question: str, articles: list[int]) -> dict[int, list[int]]:
    if not asks_for_penalty(question):
        return {}
    result: dict[int, list[int]] = {}
    rows = session.execute(
        select(Relation.target_id, Relation.source_id)
        .where(Relation.kind == PENALIZES, Relation.target_id.in_(articles))
        .order_by(Relation.id)
    )
    for target, source in rows:
        result.setdefault(target, []).append(source)
    return result
