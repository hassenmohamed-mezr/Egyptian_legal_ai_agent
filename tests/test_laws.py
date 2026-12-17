from datetime import date

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app import cli
from app.config import ROOT
from app.db.models import ArticleVersion, Law, LawNode, Relation
from app.ingestion.parse import MAIN, Article, ParsedLaw
from app.laws.importer import LawInfo, LawRejected, import_folder, import_law, publish
from app.laws.queries import find_article, find_law, links_from, links_to, path_of, text_on

LABOUR = ROOT / "sources" / "labour-law-2025"


def small_law(number, *texts, year=2030):
    info = LawInfo(
        kind="law",
        number=number,
        year=year,
        title="قانون للاختبار",
        branches=["test"],
        published_on=date(year, 1, 1),
        effective_on=date(year, 2, 1),
        source_name="اختبار",
        source_url="https://example.com",
    )
    return info, ParsedLaw(articles=[Article(MAIN, n, "", 1, [text]) for n, text in enumerate(texts, 1)])


def count(session, model):
    return session.scalar(select(func.count()).select_from(model))


def test_import_the_labour_law(session):
    law = import_folder(session, LABOUR).law
    assert law.status == "draft"
    assert count(session, ArticleVersion) == 298 + 13

    article = find_article(session, law, 145)
    assert [n.title for n in path_of(article)][0] == "علاقات العمل"
    assert "ستين يومًا" in text_on(session, article).text
    assert ("penalizes", 294) in [(link.kind, source.number) for link, source in links_to(session, article)]


def test_importing_again_replaces_the_draft(session):
    import_folder(session, LABOUR)
    before = [count(session, model) for model in (Law, LawNode, ArticleVersion, Relation)]
    import_folder(session, LABOUR)
    assert [count(session, model) for model in (Law, LawNode, ArticleVersion, Relation)] == before


def test_a_published_law_is_not_replaced(session):
    info, parsed = small_law(1, "نص المادة الأولى من هذا القانون للاختبار.")
    publish(session, import_law(session, info, parsed).law)
    with pytest.raises(ValueError, match="منشور"):
        import_law(session, info, parsed)


def test_a_law_with_errors_is_not_saved(session):
    info, parsed = small_law(1, "نص المادة الأولى من هذا القانون للاختبار.", "")
    with pytest.raises(LawRejected):
        import_law(session, info, parsed)
    assert find_law(session, 1, 2030) is None


def test_a_link_to_a_missing_law_connects_when_the_law_arrives(session):
    first = import_law(session, *small_law(1, "تطبق المادة (٢) من القانون رقم ٢ لسنة ٢٠٣٠ فى هذا الشأن.")).law
    article = find_article(session, first, 1)
    link = next(x for x in links_from(session, article) if x.target_article == 2)
    assert link.target_id is None

    texts = ("نص المادة الأولى من القانون الثانى.", "نص المادة الثانية من القانون الثانى.")
    second = import_law(session, *small_law(2, *texts)).law
    session.refresh(link)
    assert link.target_id == find_article(session, second, 2).id

    import_law(session, *small_law(2, *texts))  # a new draft must not leave the link broken
    session.refresh(link)
    assert link.target_id == find_article(session, find_law(session, 2, 2030), 2).id


def test_the_text_in_force_on_a_day(session):
    law = import_law(session, *small_law(1, "النص الأول للمادة قبل أى تعديل عليها.")).law
    article = find_article(session, law, 1)
    text_on(session, article).valid_to = date(2031, 1, 1)
    session.flush()
    session.add(
        ArticleVersion(article=article, text="النص المعدل", valid_from=date(2031, 1, 1), source_page=1)
    )
    session.flush()
    assert text_on(session, article, date(2030, 1, 1)) is None
    assert text_on(session, article, date(2030, 12, 31)).text.startswith("النص الأول")
    assert text_on(session, article, date(2031, 1, 1)).text == "النص المعدل"
    assert text_on(session, article).text == "النص المعدل"


@pytest.fixture
def command_line(settings, database, monkeypatch):
    """Commands save for real, so the law is removed afterwards."""
    url = database.engine.url.render_as_string(hide_password=False)
    monkeypatch.setattr(cli, "get_settings", lambda: settings.model_copy(update={"database_url": url}))
    yield
    with Session(database.engine) as session, session.begin():
        session.execute(delete(Law))


def test_commands(command_line, capsys):
    assert cli.main(["import", str(LABOUR)]) == 0
    assert "المواد: 298، ومواد الإصدار: 13" in capsys.readouterr().out
    assert cli.main(["publish", "14", "2025"]) == 0
    assert cli.main(["show", "14", "2025", "141"]) == 0
    assert "عقوبتها في: المادة 294" in capsys.readouterr().out
    assert cli.main(["import", str(LABOUR)]) == 1  # already published
    assert cli.main(["show", "14", "2025", "999"]) == 1
