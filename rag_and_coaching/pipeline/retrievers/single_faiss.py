"""
pipeline/retrievers/single_faiss.py — the search itself: compare a call with the rules of an index.

It keeps the TOP_K closest rules with a similarity of at least 0.35. If no rule is that close,
it keeps the single best one, so the judge never works without any rule (paper, Section 3.3.2).
class_scoped.py uses it on one intent's index; the experiments also use it on the global one.
"""
import numpy as np
from config import SIMILARITY_THRESHOLD, TOP_K


def search(queries, embedder, index, policy_map: list,
           k: int = TOP_K, threshold: float = SIMILARITY_THRESHOLD) -> list[dict]:
    """
    Find the best rules for one text (the whole call) or for a list of texts (each turn).
    With a list, a rule keeps its best score over all texts, and the total is still k rules.
    "fallback": True means no rule was close enough, so the match can be weak.
    """
    if isinstance(queries, str):
        queries = [queries]
    vecs = np.array(embedder.encode(queries, normalize_embeddings=True), dtype=np.float32)
    scores, indices = index.search(vecs, min(k, index.ntotal))

    best = {}
    for row_scores, row_indices in zip(scores, indices):
        for score, idx in zip(row_scores, row_indices):
            if idx != -1:
                best[int(idx)] = max(best.get(int(idx), -1.0), float(score))
    ranked = sorted(best.items(), key=lambda item: -item[1])[:k]

    kept     = [(idx, score) for idx, score in ranked if score >= threshold]
    fallback = not kept
    if fallback:
        kept = ranked[:1]
    return [{**policy_map[idx], "score": round(score, 4), "fallback": fallback}
            for idx, score in kept]


def retrieve(query: str, embedder, index, policy_map: list) -> str:
    """The rules found, as text for the judge. Used by the old experiments with one global index
    and kept to document them. main.py does not use it.
    """
    results = search(query, embedder, index, policy_map)
    return "\n".join(
        f"- {r['code']} — {r['source']}" if "code" in r else f"- {r['source']}"
        for r in results)
