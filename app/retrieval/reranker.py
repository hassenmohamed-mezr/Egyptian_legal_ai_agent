"""Score how well a text answers a question, with the model chosen by eval/run_eval.py.

A reranker reads the question and the text together. It is more exact than comparing vectors, but too slow for
a whole law, so it only sees the best candidates.
"""

from functools import cached_property
from typing import Protocol

from app.config import Settings


class Reranker(Protocol):
    def score(self, question: str, texts: list[str]) -> list[float]:
        """One score from 0 to 1 per text, in the order of the texts."""


class BgeReranker:
    name = "BAAI/bge-reranker-v2-m3"

    def __init__(self, settings: Settings):
        self._settings = settings

    @cached_property
    def _model(self):
        self._settings.use_models_dir()
        import torch
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(self.name, max_length=1024)
        if torch.cuda.is_available():
            model.model.half()
        return model

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(question, text) for text in texts]
        return self._model.predict(pairs, batch_size=8, show_progress_bar=False).astype("float32").tolist()
