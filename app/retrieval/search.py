"""Find the articles that answer a question."""

import re
from dataclasses import dataclass
from datetime import date

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models import ArticleVersion, Chunk, Embedding, Law, LawNode, Relation
from app.ingestion.parse import MAIN
from app.ingestion.relations import PENALIZES
from app.retrieval.arabic import normalize
from app.retrieval.embedder import Embedder
from app.retrieval.links import add_penalties, asks_for_penalty

_ARTICLE = re.compile(r"\b(?:ال|لل|بال|وال)?ماده\s*(?:رقم\s*)?\(?\s*(\d+)")
_LAW = re.compile(r"قانون\D{0,40}?(\d+)\s*(?:لسنه|/)\s*(\d{4})")


@dataclass(frozen=True)
class Hit:
    law: Law
    article: LawNode
    version: ArticleVersion
    found_by: str  # "number", "meaning" or "link"
    similarity: float | None  # only for "meaning"


def search(
    session: Session,
    embedder: Embedder,
    question: str,
    limit: int = 5,
    day: date | None = None,
    include_drafts: bool = False,
) -> list[Hit]:
    """Articles in force on a day (today by default), best first."""
    day = day or date.today()
    available = [
        ArticleVersion.valid_from <= day,
        or_(ArticleVersion.valid_to.is_(None), ArticleVersion.valid_to > day),
        *([] if include_drafts else [Law.status == "published"]),
    ]
    named = _named_in(session, question, available)
    similar = _similar(session, embedder, question, limit, available)

    ranking = list(dict.fromkeys([*named, *similar]))
    linked = add_penalties(question, ranking, _penalties(session, question, ranking[:2]))[:limit]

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
            found_by="number" if id_ in named else "meaning" if id_ in similar else "link",
            similarity=similar.get(id_),
        )
        for id_ in linked
        if id_ in found
    ]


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


def _similar(
    session: Session, embedder: Embedder, question: str, limit: int, available: list
) -> dict[int, float]:
    """Article ids by similarity. An article is as close as its closest piece."""
    distance = func.min(Embedding.vector.cosine_distance(embedder.embed([question])[0]))
    rows = session.execute(
        select(LawNode.id, distance)
        .join(ArticleVersion, ArticleVersion.article_id == LawNode.id)
        .join(Law, Law.id == LawNode.law_id)
        .join(Chunk, Chunk.version_id == ArticleVersion.id)
        .join(Embedding, Embedding.chunk_id == Chunk.id)
        .where(Embedding.model == embedder.name, *available)
        .group_by(LawNode.id)
        .order_by(distance, LawNode.id)
        .limit(limit)
    )
    return {article_id: 1 - value for article_id, value in rows}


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
