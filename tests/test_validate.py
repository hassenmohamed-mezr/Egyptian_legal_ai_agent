import pytest

from app.ingestion.parse import MAIN, Article, ParsedLaw
from app.ingestion.validate import validate

TEXT = "يلتزم صاحب العمل بتنفيذ أحكام هذا القانون والقرارات المنفذة له."


def law(*articles):
    return ParsedLaw(articles=[Article(MAIN, number, "", 1, [text]) for number, text in articles])


def errors(parsed):
    return [issue.message for issue in validate(parsed) if issue.level == "error"]


def test_the_labour_law_passes(labour_law):
    assert validate(labour_law) == []


def test_an_empty_file_is_an_error():
    assert errors(ParsedLaw())


@pytest.mark.parametrize(
    ("parsed", "expected"),
    [
        (law((1, TEXT), (3, TEXT)), "أرقام ناقصة [2]"),
        (law((1, TEXT), (1, TEXT)), "أرقام مكررة [1]"),
        (law((2, TEXT), (1, TEXT)), "غير متسلسل"),
        (law((1, "")), "بدون نص"),
        (law((1, TEXT + " ما دة) 2 (: " + TEXT)), "عنوان مادة أخرى"),
    ],
)
def test_errors(parsed, expected):
    assert any(expected in message for message in errors(parsed))


def test_a_line_outside_every_article_is_an_error():
    parsed = law((1, TEXT))
    parsed.stray.append("صفحة 3: سطر")
    assert any("صفحة 3" in message for message in errors(parsed))


def test_broken_words_are_a_warning():
    issues = validate(law((1, TEXT + " يحق للعامل ه ذا الأجر")))
    assert [issue.level for issue in issues] == ["warning"]
