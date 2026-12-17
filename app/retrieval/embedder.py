"""Turn text into vectors with the model chosen by eval/run_eval.py."""

from functools import cached_property
from typing import Protocol

from app.config import Settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Vectors of length 1, in the order of the texts."""


class BgeM3:
    """BAAI/bge-m3. It needs no instruction before a question, unlike older BGE models."""

    name = "BAAI/bge-m3"

    def __init__(self, settings: Settings):
        self._settings = settings

    @cached_property
    def _model(self):
        self._settings.use_models_dir()
        import torch
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.name)
        model.max_seq_length = 1024
        return model.half() if torch.cuda.is_available() else model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, batch_size=8, normalize_embeddings=True).astype("float32").tolist()
