"""Save a law as a draft, and publish it after review."""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app.db.models import ArticleVersion, Law, LawNode, Relation
from app.ingestion.extract import read_pdf
from app.ingestion.parse import MAIN, ParsedLaw, parse
from app.ingestion.relations import find_relations
from app.ingestion.validate import Issue, validate


class LawRejected(Exception):
    def __init__(self, issues: list[Issue]):
        super().__init__("\n".join(issue.message for issue in issues))
        self.issues = issues


class LawInfo(BaseModel):
    """What the person adding a law writes about it. Stored as law.json next to the PDF."""

    kind: str
    number: int
    year: int
    title: str
    branches: list[str]
    published_on: date
    effective_on: date
    source_name: str
    source_url: str


@dataclass(frozen=True)
class ImportResult:
    law: Law
    parsed: ParsedLaw
    issues: list[Issue]


def import_folder(session: Session, folder: Path) -> ImportResult:
    info = LawInfo(**json.loads((folder / "law.json").read_text(encoding="utf-8")))
    return import_law(session, info, parse(read_pdf(folder / "law.pdf")))


def import_law(session: Session, info: LawInfo, parsed: ParsedLaw) -> ImportResult:
    """Save as a draft, replacing an earlier draft. A published law is never replaced."""
    issues = validate(parsed)
    if any(issue.level == "error" for issue in issues):
        raise LawRejected(issues)

    existing = session.scalar(select(Law).filter_by(kind=info.kind, number=info.number, year=info.year))
    if existing is not None:
        if existing.status == "published":
            raise ValueError(f"القانون رقم {info.number} لسنة {info.year} منشور بالفعل")
        session.delete(existing)
        session.flush()

    law = Law(**info.model_dump())
    session.add(law)
    headings: list[LawNode] = []
    position = 0
    for heading in parsed.headings:
        position += 1
        headings.append(
            LawNode(
                law=law,
                parent=headings[heading.path[-1]] if heading.path else None,
                kind=heading.kind,
                scope=MAIN,
                number=heading.number,
                title=heading.title,
                position=position,
            )
        )
    articles: dict[tuple[str, int, str], LawNode] = {}
    for article in parsed.articles:
        position += 1
        articles[article.scope, article.number, article.suffix] = LawNode(
            law=law,
            parent=headings[article.path[-1]] if article.path else None,
            kind="article",
            scope=article.scope,
            number=article.number,
            suffix=article.suffix,
            position=position,
            versions=[
                ArticleVersion(text=article.text, valid_from=info.effective_on, source_page=article.page)
            ],
        )
    session.add_all([*headings, *articles.values()])
    session.flush()

    for link in find_relations(parsed):
        number, year = link.law or (info.number, info.year)
        scope, article_number = link.article or (None, None)
        session.add(
            Relation(
                source_id=articles[link.source].id,
                kind=link.kind,
                target_law_number=number,
                target_law_year=year,
                target_scope=scope,
                target_article=article_number,
                target_detail=link.detail,
                quote=link.quote,
            )
        )
    session.flush()
    connect_relations(session)
    return ImportResult(law, parsed, issues)


def connect_relations(session: Session) -> int:
    """Point links at their article wherever it is now in the database. Returns how many were connected."""
    target = aliased(LawNode)
    waiting = session.execute(
        select(Relation, target.id)
        .join(Law, (Law.number == Relation.target_law_number) & (Law.year == Relation.target_law_year))
        .join(
            target,
            (target.law_id == Law.id)
            & (target.kind == "article")
            & (target.scope == Relation.target_scope)
            & (target.number == Relation.target_article)
            & (target.suffix == ""),
        )
        .where(Relation.target_id.is_(None), Law.kind == "law")
    ).all()
    for relation, target_id in waiting:
        relation.target_id = target_id
    session.flush()
    return len(waiting)


def publish(session: Session, law: Law) -> None:
    law.status = "published"
    session.flush()
