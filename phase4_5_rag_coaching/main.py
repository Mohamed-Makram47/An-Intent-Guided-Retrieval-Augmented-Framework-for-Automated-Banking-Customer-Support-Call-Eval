"""
main.py — Phase 4 and 5: policy search -> judge -> score -> coaching.

  1. Search   : the whole call is one query in the FAISS index of its predicted intent;
                the best TOP_K rules are kept (threshold and fallback: config.py)
  2. Judge    : the full call + baseline rules + the rules found
  3. Score    : 0.5 compliance + 0.3 resolution + 0.2 communication
  4. Coaching : strengths, improvements and better phrasing

Run from phase4_5_rag_coaching/ (3 API requests per call):
    python main.py --dry-run         search only, shows the first prompt, no API calls
    python main.py --limit 1         only the first call
    python main.py                   all calls, first predicted intent
    python main.py --top3            all calls, 3 predicted intents
    python main.py --input my.json   another calls file

Calls file: a JSON list of
    {"record_id": "...", "predicted_intents": ["best", "second", "third"],
     "transcript": [{"speaker": "Agent" or "Customer", "text": "..."}]}
"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from sentence_transformers import SentenceTransformer

from config import CALLS_FILE, EMBEDDING_MODEL, LLM_MODEL, RESULTS_DIR, SIMILARITY_THRESHOLD, TOP_K
from pipeline.evaluators import call_level
from scripts.helpers.result_utils import build_result, out_of_five, save_judge_reasons_excel, save_scores_csv
from pipeline.retrievers import class_scoped
from pipeline.coaching import generate_coaching_report
from pipeline.scoring import compute_score

DIVIDER = "=" * 70
JUDGED  = ("ok", "violation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(CALLS_FILE), help="calls file (JSON)")
    parser.add_argument("--top3", action="store_true", help="search the 3 predicted intents, not only the first")
    parser.add_argument("--limit", type=int, default=None, help="only the first N calls")
    parser.add_argument("--dry-run", action="store_true", help="search only, no API calls")
    parser.add_argument("--parallel", type=int, default=5, help="calls evaluated at the same time")
    parser.add_argument("--fresh", action="store_true", help="evaluate again, even if a result is saved")
    args = parser.parse_args()

    try:
        calls = load_calls(args.input)[:args.limit]
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot use the calls file: {exc}")

    method       = "top3_intents" if args.top3 else "first_intent"
    output_dir   = Path(RESULTS_DIR) / "pipeline" / args.input.stem / method
    results_path = output_dir / "results.json"
    results      = {} 
    if results_path.exists():
        results = {r["call_id"]: r for r in json.loads(results_path.read_text(encoding="utf-8"))}

    print(f"{DIVIDER}\n  {len(calls)} calls | {method} | top {TOP_K}, similarity >= {SIMILARITY_THRESHOLD}\n{DIVIDER}")

    # Step 1: search the rules for every call (fast, no API)
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    entries, policies = {}, {}
    for call in calls:
        call_id = call["call_id"]
        entry, prompt, policies[call_id] = find_rules(call, call["intents"][:3 if args.top3 else 1], embedder)
        if args.dry_run:
            if len(entries) == 0:
                print(f"{prompt}\n{DIVIDER}")
            print(f"  {call_id}\n     rules found: "
                  f"{', '.join(r['code'] for r in entry.get('retrieved_rules', [])) or entry['overall_summary']}")
        saved = results.get(call_id, {})
        same  = saved.get("prompt_id") == entry.get("prompt_id") and saved.get("verdict") in JUDGED
        entries[call_id] = saved if same and not args.fresh else entry
    if args.dry_run:
        print("\nDry run: nothing was sent to the API and nothing was saved.")
        return

    # Step 2: judge, score and coach several calls at the same time
    todo = [c for c in calls if policies[c["call_id"]] and "coaching" not in entries[c["call_id"]]]
    results.update({i: e for i, e in entries.items() if not policies[i]})  # no manual found: saved as an error
    print(f"  To do: {len(todo)} | already done: {len(calls) - len(todo)} | {args.parallel} at a time\n", flush=True)
    pool = ThreadPoolExecutor(max_workers=args.parallel)
    jobs = [pool.submit(evaluate_call, c, entries[c["call_id"]], policies[c["call_id"]]) for c in todo]
    try:
        for done, job in enumerate(as_completed(jobs), 1):
            entry, error = job.result()
            if error and is_permanent(error) and entry["verdict"] not in JUDGED:
                raise error  # nothing new to save
            results[entry["call_id"]] = entries[entry["call_id"]] = entry
            save(results, results_path)
            codes = [v.get("violated_policy") for v in entry["violations"] or []]
            score = entry["score"]["final_score"] if "score" in entry else "NOT SCORED"
            print(f"  [{done}/{len(todo)}] {entry['call_id']}\n     judge: {entry['verdict']} {codes} | score: {score}"
                  + (f"\n     NOT FINISHED: {type(error).__name__}: {str(error)[:200]}" if error else ""), flush=True)
            if error and is_permanent(error):
                raise error
    except BaseException as exc:  # Ctrl+C, a wrong key, no credit...
        print(f"\nSTOPPED: {type(exc).__name__}: {exc}\nFinished calls are saved. Run the same command to continue.",
              flush=True)
        os._exit(1)  # do not wait for requests that are still open

    save(results, results_path)
    print_scores(list(entries.values()))
    save_reports(list(results.values()), output_dir)


def load_calls(path: Path) -> list[dict]:
    """Read and check the calls file. Any problem stops the run before an API request is made."""
    calls, seen = [], set()
    for number, record in enumerate(json.loads(path.read_text(encoding="utf-8")), 1):
        call_id = record.get("call_id") or record.get("record_id")
        if not call_id or call_id in seen:
            raise ValueError(f"record {number}: call_id or record_id is missing or repeated ({call_id})")
        if not record.get("transcript") or not record.get("predicted_intents"):
            raise ValueError(f"{call_id}: transcript or predicted_intents is missing")
        turns = [{"speaker": t["speaker"].lower(), "text": t["text"]} for t in record["transcript"]]
        if {t["speaker"] for t in turns} - {"agent", "customer"}:
            raise ValueError(f"{call_id}: the speaker must be Agent or Customer")
        seen.add(call_id)
        calls.append({"call_id": call_id, "utterances": turns, "intents": record["predicted_intents"]})
    return calls


def find_rules(call: dict, intents: list[str], embedder) -> tuple[dict, str, str]:
    """Search the rules of one call. Returns its empty result, the judge prompt and the policies text."""
    label = ", ".join(intents)
    entry = build_result(call["call_id"], label, {"verdict": "pending", "violations": []})
    try:
        rules = class_scoped.search_several(" ".join(u["text"] for u in call["utterances"]), intents, embedder)
    except FileNotFoundError as exc:  # never judge a call without policies
        return entry | {"verdict": "error", "overall_summary": str(exc)}, "", ""

    policies = class_scoped.build_policies_text(rules, label)
    prompt   = call_level.build_prompt(call["utterances"], label, policies)
    entry["retrieved_rules"] = [{k: r[k] for k in ("code", "score", "fallback")} for r in rules]
    entry["prompt_id"]       = hashlib.sha256(f"{LLM_MODEL}\n{prompt}".encode()).hexdigest()[:16]
    return entry, prompt, policies


def evaluate_call(call: dict, entry: dict, policies: str) -> tuple[dict, Exception | None]:
    """Judge -> score -> coaching for one call, in its own thread. Steps that are already saved are skipped."""
    entry = dict(entry)
    try:
        if entry["verdict"] not in JUDGED:
            entry.update(call_level.evaluate(call["utterances"], entry["fine_label_predicted"], policies))
        if entry["verdict"] in JUDGED:
            if "score" not in entry:
                entry["score"] = compute_score(entry, [u["text"] for u in call["utterances"] if u["speaker"] == "agent"])
            report = generate_coaching_report(entry)
            entry["coaching"] = {k: report[k] for k in ("strengths", "improvements", "rephrasing")}
    except Exception as exc:  # keep the finished steps; the next run continues from here
        return entry, exc
    return entry, None


def is_permanent(error: Exception) -> bool:
    """A wrong key or no credit: the next calls would fail too."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return bool(status) and 400 <= status < 500 and status not in (408, 429)


def print_scores(results: list) -> None:
    print(f"\n[Scoring] Model: {LLM_MODEL}")
    print(f"{'Call ID':<50} {'Compliance':>10} {'Resolution':>11} {'Comm':>6} {'Final':>7} {'Grade':>6} {'/5':>3}\n" + "-" * 99)
    for r in results:
        s = r.get("score")
        if s is None:
            print(f"{r['call_id']:<50} NOT SCORED (judge verdict: {r['verdict']})")
            continue
        print(f"{r['call_id']:<50} {s['policy_compliance']:>10.1f} {s['issue_resolution']['score']:>11} "
              f"{s['communication']['score']:>6} {s['final_score']:>7.1f} {s['grade']:>6} {out_of_five(s['final_score']):>3}")
    unfinished = sum("coaching" not in r for r in results)
    print(f"\nFinished: {len(results) - unfinished} | not finished: {unfinished}"
          + (" -> run the same command again to retry them" if unfinished else ""))


def save(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(results.values()), indent=2, ensure_ascii=False), encoding="utf-8")


def save_reports(results: list, folder: Path) -> None:
    print(f"\nResults saved to: {folder.resolve()}\n  results.json")
    for name, write in (("scores.csv", save_scores_csv), ("judge_reasons.xlsx", save_judge_reasons_excel)):
        try:
            write(results, folder / name)
            print(f"  {name}")
        except PermissionError:
            print(f"  NOT saved: {name} is open in Excel. Close it and run the same command again (no new API requests).")


if __name__ == "__main__":
    main()
