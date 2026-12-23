"""Prepare a law for search: split its articles and store their vectors."""

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import ArticleVersion, Chunk, Embedding, Law, LawNode
from app.laws.queries import path_of
from app.retrieval.chunker import context_line, split_article
from app.retrieval.embedder import Embedder


def index_law(session: Session, law: Law, embedder: Embedder) -> int:
    """Build the pieces and vectors again for every version of every article. Returns the number of pieces."""
    versions = session.scalars(
        select(ArticleVersion)
        .join(LawNode, LawNode.id == ArticleVersion.article_id)
        .where(LawNode.law_id == law.id)
        .order_by(LawNode.position, ArticleVersion.valid_from)
    ).all()
    session.execute(delete(Chunk).where(Chunk.version_id.in_([version.id for version in versions])))

    chunks = []
    law_name = f"{law.title} رقم {law.number} لسنة {law.year}"
    for version in versions:
        article = version.article
        headings = [node.title for node in path_of(article)]
        context = context_line(law_name, headings, article.scope, article.number, article.suffix)
        for position, text in enumerate(split_article(version.text.split("\n"))):
            chunks.append(Chunk(version_id=version.id, position=position, context=context, text=text))
    session.add_all(chunks)
    session.flush()

    vectors = embedder.embed([f"{chunk.context}\n{chunk.text}" for chunk in chunks])
    session.add_all(
        Embedding(chunk_id=chunk.id, model=embedder.name, vector=vector)
        for chunk, vector in zip(chunks, vectors, strict=True)
    )
    session.flush()
    return len(chunks)
