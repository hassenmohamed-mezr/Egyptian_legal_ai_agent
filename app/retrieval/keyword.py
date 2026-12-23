"""Keyword search (BM25)."""

import math
from collections import Counter, defaultdict

from app.retrieval.arabic import tokens

K1, B = 1.5, 0.75


class KeywordIndex:
    def __init__(self, texts: list[str]):
        documents = [Counter(tokens(text)) for text in texts]
        lengths = [sum(document.values()) for document in documents]
        average = sum(lengths) / max(len(lengths), 1) or 1
        found_in = Counter(term for document in documents for term in document)
        self.size = len(texts)
        self._weights: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, document in enumerate(documents):
            for term, count in document.items():
                rarity = math.log(1 + (self.size - found_in[term] + 0.5) / (found_in[term] + 0.5))
                weight = count * (K1 + 1) / (count + K1 * (1 - B + B * lengths[i] / average))
                self._weights[term].append((i, rarity * weight))

    def scores(self, question: str) -> list[float]:
        result = [0.0] * self.size
        for term in set(tokens(question)):
            for i, weight in self._weights.get(term, ()):
                result[i] += weight
        return result
