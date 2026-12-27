"""
Does the topic split work on the recorded call? 

It splits the call where the customer changes the topic and predicts the intent of each part.

    python scripts/evaluation/evaluate_real_call.py              no API calls
    python scripts/evaluation/evaluate_real_call.py --evaluate   also judge and score each part
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the models are already on disk
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL
from pipeline.classifier import ClassifierPipeline
from pipeline.evaluators import call_level
from pipeline.retrievers import class_scoped
from pipeline.scoring import compute_score
from pipeline.split_call_by_topic import print_segments, segment_transcript

CALL_PATH    = Path("../Data/real_call/real_call_analysis.json")
RESULTS_PATH = Path("../Data/real_call/real_call_results.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true", help="also judge and score each part (uses the API)")
    args = parser.parse_args()

    call       = json.loads(CALL_PATH.read_text(encoding="utf-8"))
    embedder   = SentenceTransformer(EMBEDDING_MODEL)
    classifier = ClassifierPipeline()
    print(f"\n{len(call['transcript'])} turns | {call['duration_seconds']:.1f} seconds")

    segments = segment_transcript(call["transcript"], embedder, min_words=8, threshold=0.50)
    print_segments(segments)

    results = []
    for segment in segments:
        if not segment["customer_turns"]:
            print(f"  Part {segment['segment_id']}: the customer says nothing, so it has no intent")
            continue
        result = {
            "call_id":              f"real_call_part_{segment['segment_id']}",
            "start_time":           segment["start_time"],
            "end_time":             segment["end_time"],
            "fine_label_predicted": classifier(" ".join(segment["customer_turns"]))["fine_label"],
        }
        print(f"  Part {segment['segment_id']}: {result['fine_label_predicted']}")
        if args.evaluate and segment["agent_turns"]:
            judge_and_score(result, segment, embedder)
        results.append(result)

    print(f"\n{len(segments)} parts | {len({r['fine_label_predicted'] for r in results})} different intents")
    if args.evaluate:
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Results saved to: {RESULTS_PATH.resolve()}")


def judge_and_score(result: dict, segment: dict, embedder) -> None:
    """The same steps as main.py, but for one part of the call."""
    intent     = result["fine_label_predicted"]
    utterances = [{"speaker": t["speaker"].lower(), "text": t["text"]} for t in segment["turns"]]
    try:
        rules = class_scoped.search_several(" ".join(u["text"] for u in utterances), [intent], embedder)
    except FileNotFoundError as exc:
        print(f"     not judged: {exc}")
        return
    result.update(call_level.evaluate(utterances, intent, class_scoped.build_policies_text(rules, intent)))
    if result["verdict"] == "error":
        print(f"     not scored: {result['overall_summary']}")
        return
    result["score"] = compute_score(result, segment["agent_turns"])
    codes = [v.get("violated_policy") for v in result["violations"]]
    print(f"     judge: {result['verdict']} {codes} | score: {result['score']['final_score']}")


if __name__ == "__main__":
    main()
