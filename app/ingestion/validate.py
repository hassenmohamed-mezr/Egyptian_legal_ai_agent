"""Check a parsed law before it is saved. Errors block saving; warnings are for the person reviewing it."""

import re
from collections import Counter
from dataclasses import dataclass

from app.ingestion.parse import ISSUANCE, MAIN, ParsedLaw

_HEADING_INSIDE = re.compile(r"(?:^|[.:]\s*)ما\s?دة\s*[()]\s*\d+\s*[()]\s*:")
_SINGLE_LETTER = re.compile(r"(?<!\S)[بتثجحخدذرزسشصضطظعغفقكلمنهيىةؤئء](?=\s)")
_PRIVATE = re.compile(r"[\ue000-\uf8ff\ufffd]")


@dataclass(frozen=True)
class Issue:
    level: str  # "error" or "warning"
    message: str


def validate(law: ParsedLaw) -> list[Issue]:
    errors, warnings = [], []
    if not law.articles:
        return [Issue("error", "لم يتم العثور على أي مادة")]

    for scope, label in ((ISSUANCE, "مواد الإصدار"), (MAIN, "مواد القانون")):
        articles = [a for a in law.articles if a.scope == scope]
        if not articles:
            continue
        numbers = [a.number for a in articles]
        missing = sorted(set(range(1, max(numbers) + 1)) - set(numbers))
        if missing:
            errors.append(f"{label}: أرقام ناقصة {missing}")
        repeated = [k for k, n in Counter((a.number, a.suffix) for a in articles).items() if n > 1]
        if repeated:
            errors.append(f"{label}: أرقام مكررة {[number for number, _ in repeated]}")
        if numbers != sorted(numbers):
            errors.append(f"{label}: الترتيب غير متسلسل")

    errors += [f"سطر خارج أي مادة، {line}" for line in law.stray]
    for article in law.articles:
        text = article.text
        if not text:
            errors.append(f"{article.name}: بدون نص")
            continue
        if _HEADING_INSIDE.search(text):
            errors.append(f"{article.name}: بداخلها عنوان مادة أخرى")
        if _PRIVATE.search(text):
            errors.append(f"{article.name}: بها رموز غير مقروءة")
        if not _balanced(text):
            warnings.append(f"{article.name}: أقواس غير متطابقة")
        if len(text) < 30:
            warnings.append(f"{article.name}: نص قصير جدًا")
        if found := _SINGLE_LETTER.findall(text):
            warnings.append(f"{article.name}: حروف منفصلة {sorted(set(found))}")
    warnings += [f"عنوان بدون اسم: {h.kind} {h.number}" for h in law.headings if not h.title]
    return [Issue("error", m) for m in errors] + [Issue("warning", m) for m in warnings]


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        depth += (char == "(") - (char == ")")
        if depth not in (0, 1):
            return False
    return depth == 0
