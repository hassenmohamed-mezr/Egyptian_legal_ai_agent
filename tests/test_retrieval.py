import json

import pytest

from app.config import ROOT
from app.ingestion.relations import PENALIZES, find_relations
from app.retrieval.arabic import normalize, stem, tokens
from app.retrieval.chunker import MAX_CHARS, chunk_law, split_article
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword import KeywordIndex
from app.retrieval.links import add_penalties


def test_normalize_unifies_spelling_and_digits():
    assert normalize("فى الأُجرة ١٤٥") == normalize("في الاجره 145")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("العامل", "عامل"),
        ("والعمال", "عمال"),
        ("إجازاته", "إجازات"),
        ("للعاملة", "عاملة"),
        ("بالأجر", "الأجر"),
    ],
)
def test_forms_of_a_word_share_a_stem(first, second):
    assert tokens(first) == tokens(second)


def test_short_words_are_not_cut_to_nothing():
    assert all(len(stem(word)) >= 3 for word in ("الف", "اجر", "ولد", "وقف"))


def test_long_lists_keep_their_introduction():
    intro = "لا يجوز الفصل إلا فى الحالات الآتية:"
    items = [f"{n}- {'نص طويل ' * 30}" for n in range(1, 8)]
    pieces = split_article([intro, *items])
    assert len(pieces) > 1
    assert all(piece.startswith(intro) for piece in pieces)
    assert all(item in "\n".join(pieces) for item in items)


def test_every_article_is_searchable_in_full(labour_law):
    chunks = chunk_law(labour_law, "قانون العمل")
    found = {}
    for chunk in chunks:
        found[chunk.article] = found.get(chunk.article, "") + "\n" + chunk.text
    for article in labour_law.articles:
        text = found[article.scope, article.number, article.suffix]
        assert all(paragraph in text for paragraph in article.paragraphs)
    longest = max(len(p) for a in labour_law.articles for p in a.paragraphs)
    assert all(len(chunk.text) <= max(MAX_CHARS, longest) + 200 for chunk in chunks)


def test_fusion_prefers_what_both_searches_found():
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])[0] == "b"


def test_penalties_are_added_only_when_asked():
    penalties = {"main:141": ["main:294"]}
    ranking = ["main:141", "main:143"]
    assert add_penalties("ما عقوبة الجزاء دون تحقيق؟", ranking, penalties) == [
        "main:141",
        "main:294",
        "main:143",
    ]
    assert add_penalties("ما إجراءات التحقيق؟", ranking, penalties) == ranking


def test_questions_point_to_real_articles(labour_law):
    names = {f"{a.scope}:{a.number}" for a in labour_law.articles}
    lines = (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines]
    assert len({q["question"] for q in questions}) == len(questions) == 60
    assert all(set(q["articles"]) <= names for q in questions)
    assert all(bool(q["articles"]) != (q["kind"] == "unanswerable") for q in questions)


def test_keyword_search_does_not_get_worse(labour_law):
    """Direct questions and questions about a penalty, with the links between articles."""
    chunks = chunk_law(labour_law, "قانون العمل رقم 14 لسنة 2025")
    index = KeywordIndex([chunk.search_text for chunk in chunks])
    penalties = {}
    for link in find_relations(labour_law):
        if link.kind == PENALIZES:
            penalties.setdefault("{}:{}".format(*link.article), []).append("{}:{}".format(*link.source[:2]))

    def first_five(question):
        ranked = sorted(zip(index.scores(question), chunks, strict=True), key=lambda pair: -pair[0])
        names = list(dict.fromkeys("{}:{}".format(*chunk.article[:2]) for _, chunk in ranked))
        return add_penalties(question, names, penalties)[:5]

    lines = (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    for question in map(json.loads, lines):
        if question["kind"] == "direct":
            assert set(question["articles"]) <= set(first_five(question["question"])), question["question"]
    assert {"main:141", "main:294"} <= set(
        first_five("ما عقوبة صاحب العمل الذي يوقع جزاء على العامل دون تحقيق؟")
    )
