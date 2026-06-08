"""
test_search.py — اختبار شامل للـ FAISS retrieval layer
يشمل: integrity check + مقارنة greedy vs MMR + عرض الـ text
"""

import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from rag.faiss_store import search_faiss, load_faiss

# مسار الـ chunks للعرض النصي
CHUNKS_PATH = root_dir / "data" / "processed" / "law_ar_rag_transformed.json"

_chunks_cache = None


def _load_chunks() -> dict:
    global _chunks_cache
    if _chunks_cache is not None:
        return _chunks_cache
    import json
    if CHUNKS_PATH.exists():
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        _chunks_cache = {c["chunk_id"]: c for c in data}
    else:
        _chunks_cache = {}
    return _chunks_cache


def test_index_integrity():
    index, metadata = load_faiss()

    print("\n" + "=" * 60)
    print("INDEX INTEGRITY CHECK")
    print("=" * 60)
    print(f"Vectors  : {index.ntotal}")
    print(f"Metadata : {len(metadata)}")
    print(f"Dimension: {index.d}")

    assert index.ntotal == len(metadata), "MISMATCH!"
    print("PASS")


def print_results(query: str, results: list, show_text: bool = True):
    chunks = _load_chunks()

    print("\n" + "=" * 60)
    print(f"QUERY: {query}")
    print("=" * 60)

    for i, r in enumerate(results, start=1):
        cid = r["chunk_id"]
        chunk = chunks.get(cid, {})
        text_preview = chunk.get("text", "")[:120] if chunk else ""

        print(f"\n[{i}]")
        print(f"Score        : {r['score']:.4f}")
        print(f"Chunk ID     : {cid}")
        print(f"Article ID   : {r['article_id']}")
        print(f"Article Title: {r['article_title']}")
        print(f"Source       : {r['source']}")
        if show_text and text_preview:
            print(f"Text Preview : {text_preview}...")


def compare_mmr_vs_greedy(query: str, top_k: int = 5):
    """مقارنة النتائج مع MMR وبدونه لنفس الـ query."""
    print("\n" + "=" * 60)
    print(f"COMPARISON — Query: {query}")
    print("=" * 60)

    greedy  = search_faiss(query, top_k=top_k, use_mmr=False)
    mmr_res = search_faiss(query, top_k=top_k, use_mmr=True, mmr_lambda=0.7)

    print(f"\n{'Greedy':^30} | {'MMR (λ=0.7)':^30}")
    print("-" * 63)
    for i in range(max(len(greedy), len(mmr_res))):
        g = greedy[i]  if i < len(greedy)  else {"chunk_id": "—", "score": 0}
        m = mmr_res[i] if i < len(mmr_res) else {"chunk_id": "—", "score": 0}
        g_str = f"{g['chunk_id']:20s} ({g['score']:.4f})"
        m_str = f"{m['chunk_id']:20s} ({m['score']:.4f})"
        print(f"{g_str:^30} | {m_str:^30}")


if __name__ == "__main__":

    test_index_integrity()

    queries = [
        "متى يتم وقف العامل عن العمل؟",
        "ما حالات وقف العامل عن العمل؟",
        "هل يجوز وقف العامل مؤقتًا؟",

        "ما عقوبة صاحب العمل المخالف؟",
        "ما الغرامة على مخالفة قانون العمل؟",
        "عقوبات مخالفة قانون العمل المصري",

        "كيف يتظلم العامل من قرار الوقف؟",
        "ما حق العامل عند وقف العمل؟",
        "هل يمكن الطعن على قرار وقف العامل؟",

        "مخالفة إلحاق العمالة بالخارج",
        "عقوبة شركات إلحاق العمالة بالخارج",

        "خصم الأجر من العامل",
        "جزاءات العامل في قانون العمل",
        "متى يتم خصم الأجر من العامل؟"
    ]

    # ── عرض النتائج مع MMR ──
    for q in queries:
        results = search_faiss(q, top_k=5, use_mmr=True)
        print_results(q, results, show_text=True)

    # ── مقارنة MMR vs Greedy على أول query ──
    compare_mmr_vs_greedy(queries[0], top_k=5)
