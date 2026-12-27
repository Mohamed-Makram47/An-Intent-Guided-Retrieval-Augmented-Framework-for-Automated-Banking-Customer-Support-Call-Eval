"""
It compares one manual or all manuals, searched with the whole call or turn by turn.
The one-manual setups get the true intent. No API calls.

    python scripts/evaluation/evaluate_retrieval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config
from pipeline.retrievers import class_scoped, single_faiss
from scripts.helpers.transcripts import load_calls



def load_labelled_calls():
    """Yield (call_id, intent, turns, needed rules, broken rules) for calls_64."""
    turns = {c["call_id"]: [u["text"] for u in c["utterances"]] for c in load_calls()}
    folder = Path("../audio_to_text/ground_truth")
    for path in sorted(folder.glob("*.json")):
        plan = {} if path.name.startswith("_") else json.loads(path.read_text(encoding="utf-8"))
        if plan.get("call_id") in turns:
            yield plan["call_id"], plan["intent"], turns[plan["call_id"]], plan["needed_rules"], plan["broken_rules"]


def mean_ci(values, n_boot=10000, seed=42):
    """Mean with a 95% bootstrap confidence interval (resampling whole calls)."""
    x   = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    b   = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]


def main():
    embedder     = SentenceTransformer(config.EMBEDDING_MODEL)
    global_index = faiss.read_index(config.GLOBAL_INDEX_PATH)
    global_map   = json.loads(Path(config.GLOBAL_MAP_PATH).read_text(encoding="utf-8"))

    calls = []
    for call_id, intent, turns, needed, broken in load_labelled_calls():
        full   = " ".join(turns)
        needed = {c for c in needed if not c.startswith("baseline:")}
        broken = {c for c in broken if not c.startswith("baseline:")}
        calls.append({
            "call_id": call_id, "intent": intent,
            "needed": sorted(needed), "broken": sorted(broken),
            "n_rules_in_manual": class_scoped.load_index(intent)[0].ntotal,
            "retrieved": {
                "class_call":       class_scoped.search(full, intent, embedder),
                "class_utterance":  class_scoped.search(turns, intent, embedder),
                "global_call":      single_faiss.search(full, embedder, global_index, global_map),
                "global_utterance": single_faiss.search(turns, embedder, global_index, global_map),
            },
        })

    def recall(call, setup, key):
        found = {r["code"] for r in call["retrieved"][setup]}
        return len(found & set(call[key])) / len(call[key])

    names = {"class_call": "Class-scoped + whole call", "class_utterance": "Class-scoped + utterance",
             "global_call": "Global + whole call", "global_utterance": "Global + utterance"}
    with_broken = [c for c in calls if c["broken"]]
    summary = {}
    for setup in names:
        got = [c["retrieved"][setup] for c in calls]
        summary[setup] = {
            "macro_recall_at_5":        mean_ci([recall(c, setup, "needed") for c in calls]),
            "broken_rules_recall_at_5": mean_ci([recall(c, setup, "broken") for c in with_broken]),
            "fallback_calls":           sum(r[0]["fallback"] for r in got),
            "mean_rules_returned":      round(float(np.mean([len(r) for r in got])), 2),
        }
    chance = lambda cs: round(float(np.mean([min(1, config.TOP_K / c["n_rules_in_manual"]) for c in cs])), 4)
    random_order = {"macro_recall_at_5": chance(calls), "broken_rules_recall_at_5": chance(with_broken)}

    print(f"\nCalls: {len(calls)} | calls with a broken intent rule: {len(with_broken)}")
    print(f"{'Setup':<28}{'Recall@5 [95% CI]':<26}{'Broken rules only':<26}{'Fallback':<10}{'Fallback rate':<15}Rules")
    fmt = lambda v: f"{v[0]*100:.1f}% [{v[1]*100:.1f}, {v[2]*100:.1f}]"
    for setup, s in summary.items():
        print(f"{names[setup]:<28}{fmt(s['macro_recall_at_5']):<26}{fmt(s['broken_rules_recall_at_5']):<26}"
              f"{s['fallback_calls']:<10}{format(s['fallback_calls'] / len(calls), '.1%'):<15}{s['mean_rules_returned']}")
    print(f"{'Random order, right intent':<28}{random_order['macro_recall_at_5']*100:<26.1f}"
          f"{random_order['broken_rules_recall_at_5']*100:.1f}")

    results_dir = Path("../Data/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "retrieval_calls_64.json"
    out.write_text(json.dumps({
        "settings": {"dataset": "calls_64", "embedding_model": config.EMBEDDING_MODEL, "top_k": config.TOP_K,
                     "threshold": config.SIMILARITY_THRESHOLD, "manuals": config.MANUALS_DIR,
                     "n_calls": len(calls), "intent": "true intent (oracle)"},
        "summary": summary, "random_order": random_order, "calls": calls,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
