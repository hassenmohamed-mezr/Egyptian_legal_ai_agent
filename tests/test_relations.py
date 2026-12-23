import pytest

from app.ingestion.parse import ISSUANCE, MAIN, Article, ParsedLaw
from app.ingestion.relations import PENALIZES, REFERS_TO, REPEALS, find_relations


def links(text, number=1, scope=MAIN):
    found = find_relations(ParsedLaw(articles=[Article(scope, number, "", 1, [text])]))
    return [(r.kind, r.law, r.article, r.detail) for r in found]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("وفقًا لنص المادة (١٢١) من هذا القانون.", [(MAIN, 121)]),
        ("المشار إليه فى المادة ٢٠ من هذا القانون", [(MAIN, 20)]),
        ("أحكام المادتين (١٣٢ و١٣٨) من هذا القانون", [(MAIN, 132), (MAIN, 138)]),
        ("أحكام المواد من (٦٢ إلى ٦٥) من هذا القانون", [(MAIN, n) for n in (62, 63, 64, 65)]),
        ("مع مراعاة أحكام هذه المادة والمواد الكيميائية، خلال ٣ أيام.", []),
    ],
)
def test_links_inside_the_law(text, expected):
    assert [article for _, _, article, _ in links(text)] == expected


def test_paragraph_numbers_are_not_mistaken_for_articles():
    assert links("أحكام المواد (٢١/بند ١، ٣٧ فقرة أولى، ٤٨) من هذا القانون") == [
        (REFERS_TO, None, (MAIN, 21), "بند ١"),
        (REFERS_TO, None, (MAIN, 37), "فقرة أولى"),
        (REFERS_TO, None, (MAIN, 48), ""),
    ]


def test_an_article_of_another_law():
    text = "وفقًا للمادة (٧٧) من قانون التأمينات الاجتماعية والمعاشات الصادر بالقانون رقم ١٤٨ لسنة ٢٠١٩"
    assert links(text) == [
        (REFERS_TO, (148, 2019), (MAIN, 77), ""),
        (REFERS_TO, (148, 2019), None, ""),
    ]


def test_a_law_named_earlier_is_recognised_later():
    text = (
        "قانون المرافعات المدنية والتجارية الصادر بالقانون رقم ١٣ لسنة ١٩٦٨. "
        "ولا تسرى المادة (٢٦٩) من قانون المرافعات المدنية والتجارية المشار إليه."
    )
    assert (REFERS_TO, (13, 1968), (MAIN, 269), "") in links(text)


def test_issuance_articles_can_point_to_both_sides():
    assert links("أحكام المادة (٢٧) من القانون المرافق", 6, ISSUANCE)[0][2] == (MAIN, 27)
    assert links("حكم المادة الثالثة عشرة من هذا القانون", 9, ISSUANCE)[0][2] == (ISSUANCE, 13)


def test_a_penalty_for_an_issuance_article(labour_law):
    by_286 = {r.article for r in find_relations(labour_law) if r.source[1] == 286}
    assert (ISSUANCE, 7) in by_286
    assert (MAIN, 24) in by_286


def test_repealed_laws():
    text = "يُلغى القانون رقم ١٢ لسنة ٢٠٠٣ بإصدار قانون العمل، والقانون رقم ١٢٥ لسنة ٢٠١٠"
    assert [(kind, law) for kind, law, _, _ in links(text)] == [(REPEALS, (12, 2003)), (REPEALS, (125, 2010))]


def test_penalties_of_the_labour_law(labour_law):
    by_294 = {r.article[1] for r in find_relations(labour_law) if r.source[1] == 294 and r.kind == PENALIZES}
    assert by_294 == {140, 141, 142, 143, 144, 145, 151, 152, 198}


def test_every_internal_link_reaches_an_article(labour_law):
    articles = {(a.scope, a.number) for a in labour_law.articles}
    internal = [r for r in find_relations(labour_law) if r.law is None]
    assert len(internal) > 200
    assert all(r.article in articles for r in internal)
