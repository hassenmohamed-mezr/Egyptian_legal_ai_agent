"""Work with laws from the command line. Run python -m app.cli --help."""

import argparse
import sys
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.answering.understand import understand
from app.config import get_settings
from app.db.database import Database
from app.db.models import LawNode, Relation
from app.ingestion.parse import article_name
from app.laws import queries
from app.laws.importer import LawRejected, import_folder, publish
from app.llm.base import LLMError
from app.llm.groq import Groq
from app.retrieval.embedder import BgeM3
from app.retrieval.index import index_law
from app.retrieval.reranker import BgeReranker
from app.retrieval.search import Searcher

KINDS = {"book": "الكتاب", "part": "الباب", "chapter": "الفصل", "section": "الفرع"}
LINKS = {"refers_to": "يحيل إلى", "penalizes": "يعاقب على مخالفة", "repeals": "يلغي"}
LINKS_BACK = {"refers_to": "أحالت إليها", "penalizes": "عقوبتها في", "repeals": "ألغتها"}


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("import", help="read law.pdf and law.json from a folder and save a draft")
    add.add_argument("folder", type=Path)
    for name, text in (
        ("show", "show an article with its place and links"),
        ("publish", "publish a draft"),
        ("index", "prepare a law for search"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("number", type=int)
        command.add_argument("year", type=int)
        if name == "show":
            command.add_argument("article", type=int)
            command.add_argument("--issuance", action="store_true", help="an article of the promulgating law")
    find = commands.add_parser("search", help="find the articles that answer a question")
    find.add_argument("question")
    find.add_argument("--drafts", action="store_true", help="also search laws that are not published")
    find.add_argument("--rewrite", action="store_true", help="first reword the question with Groq")
    options = parser.parse_args(arguments)

    database = Database(get_settings())
    try:
        database.migrate()
        with Session(database.engine) as session, session.begin():
            run = {"import": _import, "show": _show, "publish": _publish, "index": _index, "search": _search}
            return run[options.command](session, options)
    finally:
        database.close()


def _import(session: Session, options: argparse.Namespace) -> int:
    try:
        result = import_folder(session, options.folder)
    except LawRejected as rejected:
        print("لم يُحفظ القانون:")
        for issue in rejected.issues:
            print(f"  [{issue.level}] {issue.message}")
        return 1
    except ValueError as error:
        print(error)
        return 1

    law = result.law
    articles = [a for a in result.parsed.articles]
    main_count = sum(a.scope == "main" for a in articles)
    links = dict(
        session.execute(
            select(Relation.kind, func.count())
            .join(LawNode, LawNode.id == Relation.source_id)
            .where(LawNode.law_id == law.id)
            .group_by(Relation.kind)
        ).all()
    )
    print(f"حُفظت مسودة: {law.title} رقم {law.number} لسنة {law.year}")
    print(f"  المواد: {main_count}، ومواد الإصدار: {len(articles) - main_count}")
    print(f"  العناوين: {len(result.parsed.headings)}")
    print("  الروابط: " + "، ".join(f"{LINKS[kind]} {count}" for kind, count in sorted(links.items())))
    for issue in result.issues:
        print(f"  [{issue.level}] {issue.message}")
    return 0


def _show(session: Session, options: argparse.Namespace) -> int:
    law = queries.find_law(session, options.number, options.year)
    scope = "issuance" if options.issuance else "main"
    article = law and queries.find_article(session, law, options.article, scope)
    if not article:
        print("المادة غير موجودة")
        return 1
    place = " > ".join(f"{KINDS[n.kind]} {n.number}: {n.title}" for n in queries.path_of(article))
    version = queries.text_on(session, article)
    print(f"{law.title} {law.number}/{law.year} ({law.status}), المادة {article.number}")
    print(place)
    print(f"\n{version.text}\n")
    for link in queries.links_from(session, article):
        where = f"المادة {link.target_article} {link.target_detail}".strip() if link.target_article else ""
        if (link.target_law_number, link.target_law_year) != (law.number, law.year):
            where = f"{where} قانون {link.target_law_number}/{link.target_law_year}".strip()
        print(f"- {LINKS[link.kind]}: {where}")
    for link, source in queries.links_to(session, article):
        print(f"- {LINKS_BACK[link.kind]}: المادة {source.number} {link.target_detail}".rstrip())
    return 0


def _publish(session: Session, options: argparse.Namespace) -> int:
    law = queries.find_law(session, options.number, options.year)
    if law is None:
        print("القانون غير موجود")
        return 1
    publish(session, law)
    print(f"نُشر: {law.title} رقم {law.number} لسنة {law.year}")
    return 0


def _index(session: Session, options: argparse.Namespace) -> int:
    law = queries.find_law(session, options.number, options.year)
    if law is None:
        print("القانون غير موجود")
        return 1
    count = index_law(session, law, BgeM3(get_settings()))
    print(f"جاهز للبحث: {law.title} رقم {law.number} لسنة {law.year}، {count} جزء")
    return 0


def _search(session: Session, options: argparse.Namespace) -> int:
    settings = get_settings()
    searcher = Searcher(BgeM3(settings), BgeReranker(settings))
    rewrites = []
    if options.rewrite:
        if settings.groq_api_key is None:
            print("ضع GROQ_API_KEY في ملف .env أولًا")
            return 1
        try:
            issues = understand(Groq(settings.groq_api_key, settings.groq_small_model), options.question)
        except LLMError as error:
            print(f"تعذرت إعادة الصياغة، والبحث بالسؤال كما هو. {error}\n")
        else:
            print("فهمت سؤالك كده:")
            for issue in issues:
                print(f"- {issue.question}")
            print()
            rewrites = [issue.question for issue in issues]
    hits = searcher.search(session, options.question, include_drafts=options.drafts, rewrites=rewrites)
    if not hits:
        print("لا توجد نتائج. هل القانون منشور ومجهز للبحث؟")
        return 1
    how = {"number": "بالرقم", "link": "برابط العقوبة"}
    for hit in hits:
        reason = how.get(hit.found_by) or f"درجة {hit.score:.2f}"
        name = article_name(hit.article.scope, hit.article.number, hit.article.suffix)
        print(f"{name}، {hit.law.title} {hit.law.number}/{hit.law.year} [{reason}]")
        print(f"  {hit.version.text[:160].replace(chr(10), ' ')}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
