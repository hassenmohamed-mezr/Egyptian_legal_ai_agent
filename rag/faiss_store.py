"""
faiss_store.py — FAISS Retrieval Layer (Optimized)

التحسينات المُطبَّقة:
1. إزالة double normalization (كانت embedder + faiss_store كلاهما ينورملوا)
2. توحيد prefix بين indexing والـ query (كان مختلف)
3. إزالة _enrich_text الزائدة (chunks بتاعتنا تحتوي مسبقاً على prefix)
4. استخدام embed_query() بدل embed_text() للـ query (BGE-M3 asymmetric)
5. إضافة IndexHNSWFlat كخيار أسرع للـ production
6. MMR-style diversity re-ranking لتجنب تكرار نفس المادة
7. Score calibration — تقليل الـ threshold لأن الـ normalized IP scores عادةً 0.55-0.85
"""

import json
import sys
import faiss
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

INDEX_DIR = BASE_DIR / "data" / "faiss"
INDEX_PATH = INDEX_DIR / "law.index"
METADATA_PATH = INDEX_DIR / "chunks_metadata.json"

_faiss_index = None
_faiss_metadata = None

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

# الـ threshold الصحيح لـ BGE-M3 normalized cosine similarity
# المدى الفعلي للنتائج الجيدة: 0.52 – 0.87
MIN_VALID_SCORE = 0.52

# نسبة MMR — 1.0 = relevance بحتة، 0.0 = diversity بحتة
MMR_LAMBDA = 0.87

# كمية الـ overfetch للـ MMR
OVERFETCH_MULTIPLIER = 4


# ─────────────────────────────────────────────
# Utils
# ─────────────────────────────────────────────

def ensure_dirs():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)


def _is_valid_score(score: float) -> bool:
    return score >= MIN_VALID_SCORE


# ─────────────────────────────────────────────
# BUILD INDEX
# ─────────────────────────────────────────────

def build_faiss_index(dataset_path: Path, use_hnsw: bool = False):
    """
    بناء FAISS index من الـ dataset.

    Parameters
    ----------
    dataset_path : Path
        مسار ملف الـ JSON المُحوَّل.
    use_hnsw : bool
        True  → IndexHNSWFlat  (أسرع على datasets كبيرة، دقة تقريبية ممتازة)
        False → IndexFlatIP    (exact search، مثالي للـ corpus الصغير < 50k)
    """
    from rag.embedder import embed_texts

    ensure_dirs()

    with open(dataset_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    texts = []
    metadata = []
    seen = set()

    for c in chunks:
        cid = c["chunk_id"]

        if cid in seen:
            continue
        seen.add(cid)

        # الـ text بتاعنا يحتوي مسبقاً على:
        # "قانون العمل المصري - المادة X (Y) [type]: ..."
        # لا نحتاج أي enrichment إضافي — إضافة prefix فوقه تُشوّه الـ vector
        raw_text = c.get("text") or c.get("retrieval_text")
        if not raw_text:
            continue

        texts.append(raw_text)   # ← مباشرة بدون تعديل

        metadata.append({
            "chunk_id":     cid,
            "article_id":   c["article_id"],
            "article_title": c.get("article_title", ""),
        })

    print(f"[build] Embedding {len(texts)} chunks...")
    embeddings = embed_texts(texts).astype("float32")
    # embedder.py بيعمل normalize بالفعل — لا نعيد normalize هنا

    dim = embeddings.shape[1]

    if use_hnsw:
        # HNSW: أسرع بكتير على الـ search مع دقة ≈ 99%
        # M=32: عدد الـ connections لكل node (زيادة M = دقة أعلى + استهلاك أعلى)
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200   # جودة بناء الـ graph
        index.hnsw.efSearch = 128         # جودة الـ search (رفعه وقت الـ query)
    else:
        # Exact search — الخيار الأفضل على corpus صغير (< 50k chunks)
        index = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    print(f"[build] Index built: {index.ntotal} vectors, dim={dim}")

    # Atomic write
    tmp = INDEX_PATH.with_suffix(".tmp")
    faiss.write_index(index, str(tmp))
    tmp.replace(INDEX_PATH)

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"[build] Saved → {INDEX_PATH}")


# ─────────────────────────────────────────────
# LOAD INDEX
# ─────────────────────────────────────────────

def load_faiss():
    global _faiss_index, _faiss_metadata

    if _faiss_index is not None and _faiss_metadata is not None:
        return _faiss_index, _faiss_metadata

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {INDEX_PATH}. Run build_faiss_index() first."
        )

    _faiss_index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        _faiss_metadata = json.load(f)

    if _faiss_index.ntotal != len(_faiss_metadata):
        raise RuntimeError(
            f"Index/metadata mismatch: {_faiss_index.ntotal} vectors vs "
            f"{len(_faiss_metadata)} metadata entries"
        )

    return _faiss_index, _faiss_metadata


# ─────────────────────────────────────────────
# MMR RE-RANKING
# ─────────────────────────────────────────────

def _mmr_rerank(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    candidate_scores: list,
    candidate_meta: list,
    top_k: int,
    lambda_: float = MMR_LAMBDA,
) -> list:
    """
    Maximal Marginal Relevance — يختار النتائج اللي:
    - عالية الـ relevance للـ query (الـ lambda_ component)
    - متنوعة فيما بينها (الـ 1 - lambda_ component)

    بيمنع ظهور 3 chunks من نفس المادة في الـ top 5.

    MMR(d_i) = λ · sim(q, d_i) − (1−λ) · max_{d_j ∈ S} sim(d_i, d_j)
    """
    if len(candidate_vecs) == 0:
        return []

    selected_indices = []
    remaining = list(range(len(candidate_vecs)))

    for _ in range(min(top_k, len(remaining))):
        if not remaining:
            break

        if not selected_indices:
            # أول واحد: الأعلى relevance بدون تنوع
            best_idx = max(remaining, key=lambda i: candidate_scores[i])
        else:
            selected_vecs = candidate_vecs[selected_indices]

            best_score = -np.inf
            best_idx = remaining[0]

            for i in remaining:
                relevance = candidate_scores[i]

                # أقصى تشابه مع المختارين حتى الآن
                sims_with_selected = candidate_vecs[i] @ selected_vecs.T
                max_sim = float(np.max(sims_with_selected))

                mmr_score = lambda_ * relevance - (1 - lambda_) * max_sim

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [
        {
            **candidate_meta[i],
            "score": round(candidate_scores[i], 4),
            "source": "faiss",
        }
        for i in selected_indices
    ]


# ─────────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────────

def search_faiss(
    query: str,
    top_k: int = 5,
    use_mmr: bool = True,
    mmr_lambda: float = MMR_LAMBDA,
) -> list:
    """
    البحث في الـ FAISS index.

    Parameters
    ----------
    query     : الاستعلام بالعربية
    top_k     : عدد النتائج المطلوبة
    use_mmr   : تفعيل MMR re-ranking للتنوع
    mmr_lambda: 1.0 = relevance فقط، 0.5 = توازن، 0.0 = diversity فقط
    """
    # embed_query تستخدم BGE instruction prefix المناسب للـ retrieval
    from rag.embedder import embed_query

    index, metadata = load_faiss()

    q_vec = embed_query(query)
    # embedder بيعمل normalize — لا نعيد normalize هنا
    q = np.asarray(q_vec, dtype="float32").reshape(1, -1)

    fetch_k = top_k * OVERFETCH_MULTIPLIER
    scores_arr, idxs_arr = index.search(q, fetch_k)

    # جمع الـ candidates الصالحة
    candidates_meta   = []
    candidates_scores = []
    candidates_vecs   = []

    for i, idx in enumerate(idxs_arr[0]):
        if idx < 0 or idx >= len(metadata):
            continue

        score = float(scores_arr[0][i])
        if not _is_valid_score(score):
            continue

        candidates_meta.append(metadata[idx])
        candidates_scores.append(score)

        # استرجاع الـ vector من الـ index للـ MMR
        if use_mmr:
            vec = np.zeros(index.d, dtype="float32")
            index.reconstruct(int(idx), vec)
            candidates_vecs.append(vec)

    if not candidates_meta:
        return []

    if use_mmr and len(candidates_vecs) > 0:
        cand_mat = np.stack(candidates_vecs).astype("float32")
        results = _mmr_rerank(
            query_vec=q_vec,
            candidate_vecs=cand_mat,
            candidate_scores=candidates_scores,
            candidate_meta=candidates_meta,
            top_k=top_k,
            lambda_=mmr_lambda,
        )
    else:
        # Greedy top-k بدون MMR
        combined = sorted(
            zip(candidates_scores, candidates_meta),
            key=lambda x: x[0],
            reverse=True,
        )
        results = [
            {**meta, "score": round(score, 4), "source": "faiss"}
            for score, meta in combined[:top_k]
        ]

    return results


# ─────────────────────────────────────────────
# BUILD ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    dataset_path = BASE_DIR / "data" / "processed" / "law_ar_rag_transformed.json"
    build_faiss_index(dataset_path, use_hnsw=False)
