"""
Build one search index with the rules of all manuals. It is used only for the comparison in Table 9.

Run it again after any change to the manuals.

    python scripts/build_search/build_single_index.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, GLOBAL_INDEX_PATH, GLOBAL_MAP_PATH, MANUALS_DIR
from scripts.build_search.build_indexes import parse_rules


def main():
    policy_map = []
    for manual_file in sorted(Path(MANUALS_DIR).glob("*.txt")):
        for r in parse_rules(manual_file.read_text(encoding="utf-8")):
            policy_map.append({
                "code":   r["code"],
                "rule":   r["rule"],
                "source": r["rule"],
                "intent": manual_file.stem,
            })
    if not policy_map:
        raise FileNotFoundError(f"No rules found in {MANUALS_DIR}")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedder   = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embedder.encode([p["rule"] for p in policy_map], normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    # Inner product = cosine similarity, because the vectors are normalized
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    Path(GLOBAL_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(GLOBAL_INDEX_PATH))
    Path(GLOBAL_MAP_PATH).write_text(
        json.dumps(policy_map, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Global index saved: {GLOBAL_INDEX_PATH}  ({index.ntotal} rules)")


if __name__ == "__main__":
    main()
