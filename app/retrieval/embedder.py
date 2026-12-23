"""Turn text into vectors with the model chosen by eval/run_eval.py."""

from functools import cached_property
from typing import Protocol

from app.config import Settings


def precision() -> dict:
    """Load at half size on a graphics card. Loading in full and then halving needs twice the memory."""
    import torch

    return {"dtype": torch.float16} if torch.cuda.is_available() else {}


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
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.name, model_kwargs=precision())
        model.max_seq_length = 1024
        return model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, batch_size=8, normalize_embeddings=True).astype("float32").tolist()
