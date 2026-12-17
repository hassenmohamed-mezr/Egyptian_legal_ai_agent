import math
from datetime import date

import pytest
from sqlalchemy import func, select, update

from app.config import ROOT
from app.db.models import ArticleVersion, Chunk, Embedding
from app.laws.importer import import_folder, publish
from app.laws.queries import find_article, text_on
from app.retrieval.arabic import tokens
from app.retrieval.index import index_law
from app.retrieval.search import Searcher


class WordEmbedder:
    """Stands in for the real model: texts are close when they share words."""

    name = "words"

    def __init__(self):
        self.places = {}

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 4000
            for word in tokens(text):
                vector[self.places.setdefault(word, len(self.places))] += 1
            length = math.hypot(*vector) or 1
            vectors.append([value / length for value in vector])
        return vectors


@pytest.fixture
def embedder():
    return WordEmbedder()


class WordReranker:
    """Stands in for the real model: the share of the question's words found in the text."""

    def score(self, question, texts):
        asked = set(tokens(question))
        return [len(asked & set(tokens(text))) / len(asked) for text in texts]


@pytest.fixture
def searcher(embedder):
    return Searcher(embedder, WordReranker())


@pytest.fixture
def labour(session, embedder):
    law = import_folder(session, ROOT / "sources" / "labour-law-2025").law
    publish(session, law)
    index_law(session, law, embedder)
    return law


def numbers(hits):
    return [hit.article.number for hit in hits]


def test_every_piece_has_a_vector(session, labour):
    pieces = session.scalar(select(func.count()).select_from(Chunk))
    assert pieces == session.scalar(select(func.count()).select_from(Embedding)) > 311


def test_indexing_again_replaces_the_pieces(session, labour, embedder):
    before = session.scalar(select(func.count()).select_from(Chunk))
    assert index_law(session, labour, embedder) == before
    assert session.scalar(select(func.count()).select_from(Chunk)) == before


def test_search_finds_the_article(session, labour, searcher):
    hits = searcher.search(session, "فترة الاختبار فى عقد العمل لا تزيد على ثلاثة أشهر")
    assert hits[0].article.number == 90
    assert hits[0].found_by == "search"
    assert 0 < hits[0].score <= 1
    assert len({hit.article.id for hit in hits}) == len(hits) == 5


@pytest.mark.parametrize(
    "question", ["اشرح المادة ١٤٥", "ما نص المادة رقم 145 من قانون العمل رقم 14 لسنة 2025؟"]
)
def test_an_article_named_by_number_comes_first(session, labour, searcher, question):
    hit = searcher.search(session, question)[0]
    assert (hit.article.number, hit.found_by) == (145, "number")


def test_a_number_from_another_law_is_not_confused(session, labour, searcher):
    hits = searcher.search(session, "المادة 145 من القانون رقم 131 لسنة 1948")
    assert all(hit.found_by != "number" for hit in hits)


def test_the_penalty_comes_with_the_article(session, labour, searcher):
    hits = searcher.search(session, "ما عقوبة مخالفة المادة 141؟")
    assert numbers(hits)[:2] == [141, 294]
    assert hits[1].found_by == "link"


def test_drafts_are_hidden(session, labour, searcher):
    labour.status = "draft"
    session.flush()
    assert searcher.search(session, "فترة الاختبار") == []
    assert searcher.search(session, "فترة الاختبار", include_drafts=True)


def test_only_the_text_in_force_is_found(session, labour, searcher):
    article = find_article(session, labour, 90)
    text_on(session, article).valid_to = date(2026, 1, 1)
    session.flush()
    session.add(
        ArticleVersion(
            article=article, text="فترة الاختبار ستة أشهر", valid_from=date(2026, 1, 1), source_page=1
        )
    )
    session.flush()
    index_law(session, labour, searcher.embedder)

    def text_of_90(day):
        hits = searcher.search(session, "المادة 90", day=day)
        return hits[0].version.text if hits else None

    assert "ثلاثة أشهر" in text_of_90(date(2025, 12, 31))
    assert text_of_90(date(2026, 1, 1)) == "فترة الاختبار ستة أشهر"
    assert text_of_90(date(2025, 8, 31)) is None  # before the law


def test_the_reranker_decides_the_order(session, labour, searcher):
    class Prefers143:
        def score(self, question, texts):
            return [float("المادة 143" in text) for text in texts]

    searcher.reranker = Prefers143()
    hit = searcher.search(session, "الخصم من أجر العامل")[0]
    assert (hit.article.number, hit.score) == (143, 1.0)


def test_keywords_find_what_the_vectors_miss(session, labour, searcher, embedder):
    """Every vector is the same here, so only the keywords can point at the article."""
    session.execute(update(Embedding).values(vector=embedder.embed(["كلمة"])[0]))
    hits = searcher.search(session, "فترة الاختبار فى عقد العمل لا تزيد على ثلاثة أشهر")
    assert hits[0].article.number == 90


def test_keywords_notice_a_law_indexed_again(session, labour, searcher):
    searcher.search(session, "فترة الاختبار")
    before = searcher._keywords[0]
    searcher.search(session, "ساعات العمل")
    assert searcher._keywords[0] is before
    index_law(session, labour, searcher.embedder)
    searcher.search(session, "فترة الاختبار")
    assert searcher._keywords[0] != before


def test_a_rewrite_adds_what_the_original_misses(session, labour, searcher):
    question, formal = "كلام عامي مالوش علاقة", "فترة الاختبار فى عقد العمل لا تزيد على ثلاثة أشهر"
    assert 90 not in numbers(searcher.search(session, question))
    hit = searcher.search(session, question, rewrites=[formal])[0]
    assert hit.article.number == 90
    assert hit.score == searcher.search(session, formal)[0].score


def test_search_without_keywords(session, labour, embedder):
    session.execute(update(Embedding).values(vector=embedder.embed(["كلمة"])[0]))
    searcher = Searcher(embedder, WordReranker(), use_keywords=False)
    hits = searcher.search(session, "فترة الاختبار فى عقد العمل لا تزيد على ثلاثة أشهر")
    assert 90 not in numbers(hits)
