"""Turn the lines of a law into its structure: books, parts, chapters, sections and articles."""

import re
from collections import Counter
from dataclasses import dataclass, field

from app.ingestion.extract import Line

# The promulgating law and the law attached to it each count from article 1.
ISSUANCE, MAIN = "issuance", "main"
LEVELS = {"الكتاب": "book", "الباب": "part", "الفصل": "chapter", "الفرع": "section"}
ORDER = list(LEVELS.values())

_UNITS = "الأول الثاني الثالث الرابع الخامس السادس السابع الثامن التاسع العاشر".split()
_UNITS_F = "الأولى الثانية الثالثة الرابعة الخامسة السادسة السابعة الثامنة التاسعة العاشرة".split()


def _plain(word: str) -> str:
    """Egyptian printing writes a final ya without dots: الثانى is الثاني."""
    return word.replace("ى", "ي").replace("أ", "ا")


ORDINALS = {_plain(w): i for words in (_UNITS, _UNITS_F) for i, w in enumerate(words, 1)}
ORDINALS |= {_plain("الحادي"): 1, _plain("الحادية"): 1}


def ordinal(words: str) -> int | None:
    """'الثالثة عشرة' -> 13. None when the words are not a number from 1 to 19."""
    parts = [_plain(w) for w in words.split()]
    if not parts or parts[0] not in ORDINALS or len(parts) > 2:
        return None
    value = ORDINALS[parts[0]]
    if len(parts) == 2:
        return value + 10 if parts[1] in ("عشر", "عشرة") else None
    return value


_HEADING = re.compile(rf"^\(?\s*({'|'.join(LEVELS)})\s+([^\s()]+(?:\s+عشرة?)?)\s*\)?$")
_ARTICLE = re.compile(r"^مادة\s*\(\s*(\d+)\s*\)\s*(مكرر\S*(?:\s*\(?\s*\S+\s*\)?)?)?\s*:?\s*$")
_ISSUANCE_ARTICLE = re.compile(r"^\(?\s*المادة\s+([^\s()]+(?:\s+عشرة?)?)\s*\)?$")
_CLOSING = re.compile(r"^يُ?بصم هذا القانون بخاتم الدولة")


def article_name(scope: str, number: int, suffix: str = "") -> str:
    base = f"المادة {number}" + (f" {suffix}" if suffix else "")
    return base + (" إصدار" if scope == ISSUANCE else "")


@dataclass
class Article:
    scope: str
    number: int
    suffix: str  # "مكرر" articles share a number, so the suffix is part of the identity
    page: int
    paragraphs: list[str] = field(default_factory=list)
    path: tuple[int, ...] = ()  # indexes into ParsedLaw.headings, outermost first

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)

    @property
    def name(self) -> str:
        return article_name(self.scope, self.number, self.suffix)


@dataclass
class Heading:
    kind: str
    number: int
    title: str = ""
    path: tuple[int, ...] = ()


@dataclass
class ParsedLaw:
    preamble: list[str] = field(default_factory=list)  # before the first article
    closing: list[str] = field(default_factory=list)  # seal, date and signature
    headings: list[Heading] = field(default_factory=list)
    articles: list[Article] = field(default_factory=list)
    stray: list[str] = field(default_factory=list)  # lines that fit nowhere: the check reports them


def parse(lines: list[Line]) -> ParsedLaw:
    lines = _without_page_headers(lines)
    law = ParsedLaw()
    if not lines:
        return law
    margin = Counter(round(line.right) for line in lines).most_common(1)[0][0]
    has_issuance = any(_issuance_number(line.text) for line in lines)
    scope = ISSUANCE if has_issuance else MAIN
    path: tuple[int, ...] = ()
    article: Article | None = None
    heading: Heading | None = None  # a heading still waiting for its title
    closing = False
    previous: Line | None = None

    for line in lines:
        text = tidy(line.text)
        level = _HEADING.match(text)
        level_number = ordinal(level.group(2)) if level else None
        article_match = _ARTICLE.match(text)
        issuance_number = _issuance_number(text) if scope == ISSUANCE else None

        if level and level_number:
            scope, closing, article = MAIN, False, None
            kind = LEVELS[level.group(1)]
            path = tuple(i for i in path if ORDER.index(law.headings[i].kind) < ORDER.index(kind))
            heading = Heading(kind, level_number, path=path)
            law.headings.append(heading)
            path += (len(law.headings) - 1,)
        elif article_match:
            scope, closing, heading = MAIN, False, None
            suffix = tidy(article_match.group(2) or "")
            article = Article(MAIN, int(article_match.group(1)), suffix, line.page, path=path)
            law.articles.append(article)
        elif issuance_number:
            article = Article(ISSUANCE, issuance_number, "", line.page)
            law.articles.append(article)
        elif scope == ISSUANCE and (closing or _CLOSING.match(text)):
            closing, article = True, None
            law.closing.append(text)
        elif article is not None:
            if not article.paragraphs or _starts_paragraph(line, previous, margin):
                article.paragraphs.append(text)
            else:
                article.paragraphs[-1] = tidy(f"{article.paragraphs[-1]} {text}")
        elif heading is not None:
            heading.title = tidy(f"{heading.title} {text}")
        elif not law.articles:
            law.preamble.append(text)
        else:
            law.stray.append(f"صفحة {line.page}: {text}")
        previous = line
    return law


def tidy(text: str) -> str:
    """Fix spacing only. Words, numbers and marks stay as printed."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([،؛:.)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"([،؛:])(?=[^\s\d)])", r"\1 ", text)
    text = re.sub(r"^(\d+)\s*-\s*", r"\1- ", text)
    return text.strip()


def _issuance_number(text: str) -> int | None:
    match = _ISSUANCE_ARTICLE.match(tidy(text))
    return ordinal(match.group(1)) if match else None


def _without_page_headers(lines: list[Line]) -> list[Line]:
    """Drop the line at the top of each page when most pages repeat it with another page number."""
    top: dict[int, Line] = {}
    for line in lines:
        if line.page not in top or line.baseline > top[line.page].baseline:
            top[line.page] = line

    def shape(line: Line) -> str:
        return " ".join(re.sub(r"\d+", "", line.text).split())

    shapes = Counter(shape(line) for line in top.values())
    repeated = {s for s, n in shapes.items() if n > 2 and n > len(top) / 4}
    headers = {id(line) for line in top.values() if shape(line) in repeated}
    return [line for line in lines if id(line) not in headers]


def _starts_paragraph(line: Line, previous: Line, margin: float) -> bool:
    """A paragraph or list item starts with an indent. Lines that continue an item are indented more."""
    indent = margin - line.right
    if 12 <= indent <= 32:
        return True
    return indent < 12 and previous.text.rstrip().endswith(".") and previous.left > line.left + 60
