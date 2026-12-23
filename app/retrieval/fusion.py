"""Combine rankings."""

from collections import defaultdict
from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hashable]], k: int = 60) -> list:
    """Each list votes 1 / (k + rank). Only positions count, so different scores are never compared."""
    votes: dict[Hashable, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            votes[item] += 1 / (k + rank)
    return sorted(votes, key=lambda item: -votes[item])
