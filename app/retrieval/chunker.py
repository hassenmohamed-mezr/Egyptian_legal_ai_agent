"""Split articles into pieces small enough to search, each able to stand on its own."""

import re
from dataclasses import dataclass

from app.ingestion.parse import ISSUANCE, ParsedLaw, article_name

MAX_CHARS = 900
_ITEM = re.compile(r"^(?:\d+-|\(\w\))")


@dataclass(frozen=True)
class Chunk:
    article: tuple[str, int, str]  # scope, number, suffix
    order: int
    text: str  # words of the law only
    context: str  # law, headings and article number, added before searching

    @property
    def search_text(self) -> str:
        return f"{self.context}\n{self.text}"


def context_line(law_name: str, headings: list[str], scope: str, number: int, suffix: str = "") -> str:
    if scope == ISSUANCE:
        headings = ["مواد الإصدار"]
    return " - ".join([law_name, *headings, article_name(scope, number, suffix)])


def chunk_law(law: ParsedLaw, law_name: str) -> list[Chunk]:
    chunks = []
    for article in law.articles:
        headings = [law.headings[i].title for i in article.path]
        context = context_line(law_name, headings, article.scope, article.number, article.suffix)
        key = (article.scope, article.number, article.suffix)
        for order, text in enumerate(split_article(article.paragraphs)):
            chunks.append(Chunk(key, order, text, context))
    return chunks


def split_article(paragraphs: list[str]) -> list[str]:
    """Join whole paragraphs up to MAX_CHARS. When a list is split, each part repeats its introduction."""
    pieces: list[list[str]] = [[]]
    intro = ""
    for paragraph in paragraphs:
        is_item = bool(_ITEM.match(paragraph))
        size = sum(len(p) + 1 for p in pieces[-1])
        if pieces[-1] and size + len(paragraph) > MAX_CHARS:
            pieces.append([intro] if is_item and intro else [])
        pieces[-1].append(paragraph)
        if not is_item:
            intro = paragraph if paragraph.endswith(":") else ""
    return ["\n".join(piece) for piece in pieces]
