import pytest

from app.ingestion.parse import ISSUANCE, MAIN, ordinal, tidy


def article(law, number, scope=MAIN):
    return next(a for a in law.articles if (a.scope, a.number) == (scope, number))


@pytest.mark.parametrize(
    ("words", "number"),
    [
        ("الأول", 1),
        ("الثانى", 2),
        ("العاشرة", 10),
        ("الحادية عشرة", 11),
        ("الثالثة عشرة", 13),
        ("المختصة", None),
    ],
)
def test_ordinal(words, number):
    assert ordinal(words) == number


def test_tidy_changes_spacing_only():
    assert (
        tidy("حكم المادة ( ١٣٩ ) من القانون ، وبين  أى جزاء .")
        == "حكم المادة (١٣٩) من القانون، وبين أى جزاء."
    )


def test_every_article_is_found_once_and_in_order(labour_law):
    numbers = {
        scope: [a.number for a in labour_law.articles if a.scope == scope] for scope in (ISSUANCE, MAIN)
    }
    assert numbers[ISSUANCE] == list(range(1, 14))
    assert numbers[MAIN] == list(range(1, 299))
    assert labour_law.stray == []


def test_every_printed_letter_is_kept(labour_lines, labour_law):
    """Headings, articles, opening and closing together hold all the text except the page headers."""

    def letters(text):
        return sum(c.isalpha() for c in text)

    headers = [line for line in labour_lines if "الجريدة الرسمية – العدد" in line.text]
    assert len(headers) == 110
    printed = letters("".join(line.text for line in labour_lines)) - letters("".join(h.text for h in headers))
    kept = labour_law.preamble + labour_law.closing + [a.text for a in labour_law.articles]
    kept += [h.title for h in labour_law.headings]
    number_lines = [
        line.text
        for line in labour_lines
        if line.text.lstrip("( ").startswith(
            ("مادة (", "المادة ال", "الكتاب ال", "الباب ال", "الفصل ال", "الفرع ال")
        )
        and len(line.text) < 30
    ]
    assert printed == letters("".join(kept)) + letters("".join(number_lines))


def test_structure(labour_law):
    names = [(h.kind, h.number) for h in labour_law.headings]
    assert [n for kind, n in names if kind == "book"] == [1, 2, 3, 4, 5]
    assert all(h.title for h in labour_law.headings)
    path = [labour_law.headings[i].title for i in article(labour_law, 145).path]
    assert path == ["علاقات العمل", "علاقات العمل الفردية", "واجبات العمال ومساءلتهم"]


# What the previous version got wrong.


@pytest.mark.parametrize(
    ("number", "start"),
    [(45, "مع مراعاة حكم المادة (٤٠)"), (129, "للعامل الحق"), (141, "لا يجوز توقيع جزاء")],
)
def test_articles_that_used_to_be_merged_into_the_one_before(labour_law, number, start):
    assert article(labour_law, number).text.startswith(start)
    assert start not in article(labour_law, number - 1).text


def test_deadline_that_used_to_be_lost(labour_law):
    assert "الفصل فى النزاع خلال خمسة وأربعين يومًا من تاريخ الإحالة إليها" in article(labour_law, 230).text


def test_sentence_that_used_to_be_scrambled(labour_law):
    assert "فإذا قضى برفض الطلب يُعاد لعمله فور انتهاء مدة إيقافه الأخيرة." in article(labour_law, 147).text


def test_list_items_stay_on_their_own_lines(labour_law):
    lines = article(labour_law, 139).paragraphs
    assert len(lines) == 9
    assert lines[1] == "١- الإنذار الكتابي."
