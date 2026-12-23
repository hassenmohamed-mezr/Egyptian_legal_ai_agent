"""Find the links that an article states itself: to other articles and to other laws. Rules only, no LLM."""

import re
from dataclasses import dataclass

from app.ingestion.parse import ISSUANCE, MAIN, Article, ParsedLaw, ordinal

REFERS_TO, PENALIZES, REPEALS = "refers_to", "penalizes", "repeals"

_MENTION = re.compile(
    r"(?<![\u0621-\u0652])(?:[وفبك]|لل?|بال|وال|فال|كال|ال)*(?:مادة|مادتين|مادتان|مواد)(?![\u0621-\u0652])"
)
_ITEM = r"\d+(?:\s*/?\s*(?:فقرة|بند)\s*\(?\s*[^\s،()]+)?"
_LIST = re.compile(rf"\s*(?:من\s+)?\(?\s*({_ITEM}(?:\s*(?:،\s*و?|و|إلى)\s*\(?\s*{_ITEM}\)?)*)\s*\)?")
_ORDINAL = re.compile(r"\s+(\S+(?:\s+عشرة?)?)(?=\s|[،.]|$)")
_FROM_ISSUANCE = re.compile(r"\s*من مواد إصدار هذا القانون")
_LAW = re.compile(r"(?:ال|بال|لل|وال)?قانون رقم (\d+) لسنة (\d{4})")
_NAMED_LAW = re.compile(
    r"قانون ((?:(?!قانون)[^.،():\n]){3,90}?)\s+(?:الصادر |المنشأة? )بالقانون رقم (\d+) لسنة (\d{4})"
)


@dataclass(frozen=True)
class Relation:
    source: tuple[str, int, str]  # scope, number, suffix
    kind: str
    law: tuple[int, int] | None  # number and year of another law, None for this law
    article: tuple[str, int] | None  # scope and number, None when the whole law is meant
    detail: str  # for example "فقرة ثالثة"
    quote: str  # the words the link was read from


def find_relations(law: ParsedLaw) -> list[Relation]:
    known_laws: dict[str, tuple[int, int]] = {}
    for article in law.articles:
        for match in _NAMED_LAW.finditer(article.text):
            known_laws.setdefault(match.group(1).strip(), (int(match.group(2)), int(match.group(3))))

    found: dict[tuple, Relation] = {}
    for article in law.articles:
        for relation in [*_article_links(article, known_laws), *_law_links(article)]:
            key = (relation.source, relation.kind, relation.law, relation.article, relation.detail)
            found.setdefault(key, relation)
    return list(found.values())


def _article_links(article: Article, known_laws: dict[str, tuple[int, int]]) -> list[Relation]:
    links = []
    text = article.text
    for mention in _MENTION.finditer(text):
        listed = _LIST.match(text, mention.end())
        if listed:
            targets, end = _numbers(listed.group(1)), listed.end()
        else:
            word = _ORDINAL.match(text, mention.end())
            number = ordinal(word.group(1)) if word else None
            # Only articles of the promulgating law are numbered in words.
            if not number or not (article.scope == ISSUANCE or _FROM_ISSUANCE.match(text, word.end())):
                continue  # "هذه المادة", "المواد الكيميائية"
            targets, end = [(number, "")], word.end()

        sentence = text[_sentence_start(text, mention.start()) : end].replace("ُ", "")
        penalty = "عاقب" in sentence and ("يخالف" in sentence or "خالف أحكام" in sentence)
        scope, other = _which_law(text[end : end + 160], article.scope, known_laws)
        quote = text[max(0, mention.start() - 40) : end + 40].replace("\n", " ").strip()
        for number, detail in targets:
            if other is None and (scope, number) == (article.scope, article.number):
                continue
            kind = PENALIZES if penalty and other is None else REFERS_TO
            links.append(Relation(_key(article), kind, other, (scope, number), detail, quote))
    return links


def _which_law(
    after: str, scope: str, known_laws: dict[str, tuple[int, int]]
) -> tuple[str, tuple[int, int] | None]:
    """Read the words after the number: this law, the attached law, or another law."""
    after = after.lstrip(" )،")
    if _FROM_ISSUANCE.match(after):
        return ISSUANCE, None
    if after.startswith("من القانون المرافق"):
        return MAIN, None
    named = re.match(r"من قانون ([^.\n]+)", after)
    if named:
        if number := _LAW.search(named.group(1)):
            return MAIN, (int(number.group(1)), int(number.group(2)))
        for name, number_year in known_laws.items():
            if named.group(1).startswith(name):
                return MAIN, number_year
    if direct := re.match(r"من " + _LAW.pattern, after):
        return MAIN, (int(direct.group(1)), int(direct.group(2)))
    return scope, None


def _law_links(article: Article) -> list[Relation]:
    links = []
    for match in _LAW.finditer(article.text):
        before = article.text[_sentence_start(article.text, match.start()) : match.start()].replace("ُ", "")
        kind = REPEALS if re.match(r"\s*(?:و|كما )?[يت]لغى\b", before) else REFERS_TO
        quote = article.text[max(0, match.start() - 60) : match.end()].replace("\n", " ").strip()
        links.append(
            Relation(_key(article), kind, (int(match.group(1)), int(match.group(2))), None, "", quote)
        )
    return links


def _sentence_start(text: str, position: int) -> int:
    return max(text.rfind(".", 0, position), text.rfind("\n", 0, position)) + 1


def _numbers(text: str) -> list[tuple[int, str]]:
    result: list[tuple[int, str]] = []
    joined_by_range = False
    for part in re.finditer(rf"({_ITEM})|(إلى)", text):
        if part.group(2):
            joined_by_range = True
            continue
        number, detail = re.match(r"(\d+)\s*/?\s*(.*)", part.group(1)).groups()
        value = int(number)
        if joined_by_range and result:
            result += [(n, "") for n in range(result[-1][0] + 1, value)]
            joined_by_range = False
        result.append((value, detail.strip()))
    return result


def _key(article: Article) -> tuple[str, int, str]:
    return article.scope, article.number, article.suffix
