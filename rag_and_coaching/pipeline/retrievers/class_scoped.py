"""
pipeline/retrievers/class_scoped.py — searches only the manual of the call's intent.

Every banking intent has its own rules and its own index. Searching only there keeps rules
from other topics away from the judge (paper, Section 3.3.2). The risk is the intent itself:
if it is wrong, the judge gets the wrong rules and cannot notice it.
"""
import json
from pathlib import Path

import faiss

from config import INDEXES_DIR, MANUALS_DIR, MAPS_DIR, TOP_K
from pipeline.retrievers import single_faiss

BASELINE_DIR = Path(MANUALS_DIR) / "baseline"

_cache: dict = {}  # intent -> (index, rules)


def load_index(fine_label: str):
    """Load one intent's index and its rules. They stay in memory for the next calls."""
    name = fine_label.replace("?", "")  # "reverted_card_payment?" has no "?" in its file name
    if name not in _cache:
        index_path = Path(INDEXES_DIR) / f"{name}.faiss"
        map_path   = Path(MAPS_DIR) / f"{name}.json"
        if not index_path.exists() or not map_path.exists():
            raise FileNotFoundError(f"No FAISS index for class: {fine_label}")
        _cache[name] = (faiss.read_index(str(index_path)),
                        json.loads(map_path.read_text(encoding="utf-8")))
    return _cache[name]


def search(queries, fine_label: str, embedder) -> list[dict]:
    """The paper's method: the best rules from one intent's manual."""
    index, policy_map = load_index(fine_label)
    return single_faiss.search(queries, embedder, index, policy_map)


def search_several(queries, fine_labels: list[str], embedder) -> list[dict]:
    """
    Search several intents and keep the best TOP_K rules of all (main.py --top3, not in the paper).
    The total stays TOP_K, so the judge never gets more rules than with one intent.
    """
    found  = [rule for label in fine_labels for rule in search(queries, label, embedder)]
    ranked = sorted(found, key=lambda r: -r["score"])
    # A weak rule (under the threshold) is used only if no intent has a good one
    return [r for r in ranked if not r["fallback"]][:TOP_K] or ranked[:1]


def build_policies_text(rules: list[dict], fine_label: str) -> str:
    """
    The rules as the judge reads them. The baseline rules are always added, because they apply
    to every call and do not depend on the search.
    """
    baseline = "\n".join(f.read_text(encoding="utf-8").strip()
                         for f in sorted(BASELINE_DIR.glob("*.txt")))
    if not baseline:
        raise FileNotFoundError(f"No baseline rules in {BASELINE_DIR}")
    found = "\n".join(f"- {r['code']} — {r['rule']}" for r in rules)
    return (
        f"[BASELINE POLICIES - Apply to every call]\n{baseline}\n\n"
        f"[INTENT-SPECIFIC POLICIES: {fine_label}]\n{found}"
    )
