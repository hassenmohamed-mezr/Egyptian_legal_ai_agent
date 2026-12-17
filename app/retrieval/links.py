"""Use the links between articles to complete search results."""

from collections.abc import Hashable, Mapping, Sequence
from typing import TypeVar

from app.retrieval.arabic import tokens

_PENALTY_WORDS = set(tokens("عقوبة عقوبات يعاقب غرامة جزاء الحبس"))


Article = TypeVar("Article", bound=Hashable)


def asks_for_penalty(question: str) -> bool:
    return bool(_PENALTY_WORDS & set(tokens(question)))


def add_penalties(
    question: str, ranking: Sequence[Article], penalties: Mapping[Article, Sequence[Article]], top: int = 2
) -> list[Article]:
    """Put the penalty right after the article it protects, when the question asks for a penalty.

    Penalty articles only give numbers ("whoever violates articles 140, 141..."), so their words never match.
    """
    if not asks_for_penalty(question):
        return list(ranking)
    result: list[Article] = []
    for position, article in enumerate(ranking):
        group = [article, *penalties.get(article, ())] if position < top else [article]
        result += [name for name in group if name not in result]
    return result
