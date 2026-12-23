"""Read laws from the database."""

from datetime import date

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db.models import ArticleVersion, Law, LawNode, Relation
from app.ingestion.parse import MAIN


def find_law(session: Session, number: int, year: int, kind: str = "law") -> Law | None:
    return session.scalar(select(Law).filter_by(kind=kind, number=number, year=year))


def find_article(
    session: Session, law: Law, number: int, scope: str = MAIN, suffix: str = ""
) -> LawNode | None:
    return session.scalar(
        select(LawNode).filter_by(law_id=law.id, kind="article", scope=scope, number=number, suffix=suffix)
    )


def text_on(session: Session, article: LawNode, day: date | None = None) -> ArticleVersion | None:
    """The version in force on a day, or the current one."""
    query = select(ArticleVersion).filter_by(article_id=article.id)
    if day is None:
        return session.scalar(query.where(ArticleVersion.valid_to.is_(None)))
    return session.scalar(
        query.where(
            ArticleVersion.valid_from <= day,
            or_(ArticleVersion.valid_to.is_(None), ArticleVersion.valid_to > day),
        )
    )


def path_of(article: LawNode) -> list[LawNode]:
    """The headings above an article, outermost first."""
    path, node = [], article.parent
    while node is not None:
        path.insert(0, node)
        node = node.parent
    return path


def links_from(session: Session, article: LawNode) -> list[Relation]:
    return list(session.scalars(select(Relation).filter_by(source_id=article.id).order_by(Relation.id)))


def links_to(session: Session, article: LawNode) -> list[tuple[Relation, LawNode]]:
    return [
        tuple(row)
        for row in session.execute(
            select(Relation, LawNode)
            .join(LawNode, LawNode.id == Relation.source_id)
            .where(Relation.target_id == article.id)
            .order_by(LawNode.position)
        )
    ]
