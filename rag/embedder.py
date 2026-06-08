import os
import torch
import numpy as np
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

hf_token = os.environ.get("HF_TOKEN")

_model = None

# BGE-M3 retrieval instruction — مُدرَّب عليها الموديل تحديداً لـ asymmetric retrieval
# الـ document side لا تحتاج instruction (الـ passages تُضاف as-is)
BGE_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


def get_model():
    global _model

    if _model is not None:
        return _model

    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"

    _model = SentenceTransformer(
        "BAAI/bge-m3",
        token=hf_token,
        device=device,
    )

    # FP16 على GPU فقط — على CPU يخلي float32 لدقة أعلى
    if device == "cuda":
        _model.half()

    return _model


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def embed_query(query: str) -> np.ndarray:
    """
    تضمين الاستعلام مع instruction خاص بالـ retrieval.
    BGE-M3 مُدرَّب على asymmetric retrieval:
      - Query   → مع instruction prefix
      - Document → بدون instruction
    """
    model = get_model()
    instructed = BGE_QUERY_INSTRUCTION + query

    with torch.inference_mode():
        vec = model.encode(instructed, normalize_embeddings=False)

    vec = np.asarray(vec, dtype="float32")
    return _normalize(vec)


def embed_text(text: str) -> np.ndarray:
    """
    تضمين chunk واحد (document side) — بدون instruction.
    normalize_embeddings=False لأننا نعمل normalize يدوياً مرة واحدة.
    """
    model = get_model()

    with torch.inference_mode():
        vec = model.encode(text, normalize_embeddings=False)

    vec = np.asarray(vec, dtype="float32")
    return _normalize(vec)


def embed_texts(texts: list) -> np.ndarray:
    """
    تضمين batch من الـ chunks (document side) — بدون instruction.
    """
    model = get_model()

    with torch.inference_mode():
        vecs = model.encode(
            texts,
            batch_size=16,
            show_progress_bar=True,
            normalize_embeddings=False,   # نعمل normalize يدوياً مرة واحدة
        )

    vecs = np.asarray(vecs, dtype="float32")

    # L2 normalize — مرة واحدة بس
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms

    return vecs
