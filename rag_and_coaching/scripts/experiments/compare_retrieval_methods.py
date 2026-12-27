"""
scripts/experiments/compare_retrieval_methods.py — the full retrieval table: correct intent and rules found.
  first intent | top 3 together | best of 3 (3 versions of the call text) | true intent
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the search model is already on disk
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL
from pipeline.retrievers import class_scoped
from scripts.helpers.transcripts import load_transcribed_calls

VERSIONS = {
    "whole call":           lambda turns: turns,
    "no first / last turn": lambda turns: turns[1:-1],
    "customer words only":  lambda turns: [t for t in turns if t["speaker"] == "customer"],
}


PLANS_DIR = Path("../audio_to_text/ground_truth")


def intent_rules(codes) -> set[str]:
    return {c for c in codes if not c.startswith("baseline")}  # baseline rules are always sent to the judge


def main():
    calls    = load_transcribed_calls()
    plans    = {p["call_id"]: p for p in (json.loads(f.read_text(encoding="utf-8")) for f in PLANS_DIR.glob("*.json"))}
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    texts    = [" ".join(t["text"] for t in c["utterances"]) for c in calls]

    # Step 1: the intent (or intents) each method uses for every call
    used = {"1. First intent":    [c["predicted_intents"][:1] for c in calls],
            "2. Top 3 together":  [c["predicted_intents"] for c in calls]}
    for number, (name, pick) in enumerate(VERSIONS.items(), 3):
        used[f"{number}. Best of 3: {name}"] = [
            [best_match(" ".join(t["text"] for t in pick(c["utterances"])), c["predicted_intents"], embedder)]
            for c in calls]
    used["True intent (ground truth)"] = [[c["fine_label"]] for c in calls]

    # Step 2: the rules found. The search always uses the whole call, so only the choice of manual differs
    header = f"{'Method':<36}{'Correct intent':>18}{'Recall (broken)':>18}{'Recall (needed)':>19}{'Precision':>12}"
    line   = "-" * len(header)
    print(f"\n{line}\n{header}\n{line}")
    for name, labels in used.items():
        broken, needed, useful = [0, 0], [0, 0], [0, 0]
        for call, text, chosen in zip(calls, texts, labels):
            plan  = plans[call["original_call_id"]]
            found = {r["code"] for r in class_scoped.search_several(text, chosen, embedder)}
            for count, rules, total in ((broken, intent_rules(plan["broken_rules"]), None),
                                        (needed, intent_rules(plan["needed_rules"]), None),
                                        (useful, intent_rules(plan["needed_rules"]), found)):
                count[0] += len(rules & found)
                count[1] += len(rules if total is None else total)
        right = [sum(c["fine_label"] in chosen for c, chosen in zip(calls, labels)), len(calls)]
        if name.startswith("True"):
            print(line)
        print(f"{name:<36}{show(right):>18}{show(broken):>18}{show(needed):>19}{100 * useful[0] / useful[1]:>11.1f}%")
    print(f"""{line}
Correct intent : the right manual was used (top 3 together: it is one of the 3)
Recall (broken): of the rules the agent broke, how many were found
Recall (needed): of all the rules that apply to the call, how many were found
Precision      : of the rules found, how many apply to the call
Baseline rules are not counted. True intent is a reference, not a method.""")


def best_match(text: str, intents: list[str], embedder) -> str:
    scores = class_scoped.score_intents(text, intents, embedder)
    return max(scores, key=scores.get)


def show(count: list[int]) -> str:
    return f"{count[0]}/{count[1]} ({100 * count[0] / count[1]:.1f}%)"


if __name__ == "__main__":
    main()
