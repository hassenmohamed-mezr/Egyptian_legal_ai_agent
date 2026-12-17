"""Use the links between articles to complete search results."""

from collections.abc import Mapping, Sequence

from app.retrieval.arabic import tokens

_PENALTY_WORDS = set(tokens("عقوبة عقوبات يعاقب غرامة جزاء الحبس"))


def asks_for_penalty(question: str) -> bool:
    return bool(_PENALTY_WORDS & set(tokens(question)))


def add_penalties(
    question: str, ranking: Sequence[str], penalties: Mapping[str, Sequence[str]], top: int = 2
) -> list[str]:
    """Put the penalty right after the article it protects, when the question asks for a penalty.

    Penalty articles only give numbers ("whoever violates articles 140, 141..."), so their words never match.
    """
    if not asks_for_penalty(question):
        return list(ranking)
    result: list[str] = []
    for position, article in enumerate(ranking):
        group = [article, *penalties.get(article, ())] if position < top else [article]
        result += [name for name in group if name not in result]
    return result
