"""
Build one search index for each intent, from its policy manual.

Run it again after any change to the manuals.

    python scripts/build_search/build_indexes.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config

MANUALS_DIR     = Path(config.MANUALS_DIR)
INDEXES_DIR     = Path(config.INDEXES_DIR)
MAPS_DIR        = Path(config.MAPS_DIR)
EMBEDDING_MODEL = config.EMBEDDING_MODEL

RULE_LINE = re.compile(r"^-\s*(\S+:[RB]\d+)\s*[—–-]\s*(.+)$")


def parse_rules(text: str) -> list[dict]:
    """Return [{code, rule}] for every rule line. Fails on a malformed rule line."""
    rules = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("-"):
            continue
        match = RULE_LINE.match(stripped)
        if match is None:
            raise ValueError(f"Rule line without a code: {stripped[:80]}")
        rules.append({"code": match.group(1), "rule": match.group(2).strip()})
    return rules


def build_indexes():
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)

    manual_files = sorted(MANUALS_DIR.glob("*.txt"))
    if not manual_files:
        raise FileNotFoundError(f"No .txt files found in {MANUALS_DIR}/")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    total = len(manual_files)
    skipped, built = 0, 0

    for i, path in enumerate(manual_files, 1):
        fine_label = path.stem  # filename without .txt

        index_path = INDEXES_DIR / f"{fine_label}.faiss"
        map_path   = MAPS_DIR    / f"{fine_label}.json"

        text  = path.read_text(encoding="utf-8")
        rules = parse_rules(text)

        if not rules:
            print(f"[{i:02d}/{total}] WARN  {fine_label} — no rules parsed, skipping")
            skipped += 1
            continue

        # Embed rules → shape (n_rules, 384)
        embeddings = model.encode([r["rule"] for r in rules], normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build IndexFlatIP (inner product = cosine on normalised vectors)
        dim   = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        # Save index
        faiss.write_index(index, str(index_path))

        # Save metadata map: list of {code, rule, source}
        policy_map = [{"code": r["code"], "rule": r["rule"], "source": fine_label} for r in rules]
        map_path.write_text(json.dumps(policy_map, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"[{i:02d}/{total}] OK    {fine_label}  ({len(rules)} rules)")
        built += 1

    print(f"\nDone. {built} built, {skipped} skipped.")
    print(f"Indexes -> {INDEXES_DIR.resolve()}")
    print(f"Maps    -> {MAPS_DIR.resolve()}")


if __name__ == "__main__":
    build_indexes()
