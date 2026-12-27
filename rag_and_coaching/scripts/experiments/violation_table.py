"""
Did the judge find the mistakes that were planted in the calls?

It compares the saved judge results with the planted mistakes and prints precision, recall and F1.
A mistake that the agent corrected during the call is not counted. No API calls.

    python scripts/experiments/violation_table.py --results ../Data/results/<file>.json

It reads the saved judge results, and the results.json that main.py writes for the 128 calls.
"""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.helpers.result_utils import out_of_five

PLANS_DIR  = Path("../audio_to_text/ground_truth")
CATEGORIES = ["good", "bad", "incomplete", "ambiguous", "recovery"]
HEADER     = ["Category", "Calls (N)", "Expected (%)", "Detected (%)", "Mean detected", "Mean compliance (%)"]
SCORE_HEADER = ["Category", "Calls (N)", "Compliance (50%)", "Resolution (30%)", "Communication (20%)",
                "Final /100", "Overall /5", "A/B/C/D"]


def link_to_originals(results: list[dict]) -> list[dict]:
    """
    main.py knows each recording only by its record_id. Add the original call, the audio
    condition and the true intent, so the result can be compared with the answer key.
    """
    if not any(r["call_id"].startswith("asr_") and "original_call_id" not in r for r in results):
        return results
    from scripts.helpers.transcripts import load_transcribed_calls
    calls = {c["record_id"]: c for c in load_transcribed_calls()}
    linked = []
    for r in results:
        c = calls.get(r["call_id"])
        if c:
            r = r | {"call_id": c["call_id"], "original_call_id": c["original_call_id"],
                     "condition": c["condition"], "fine_label_expected": c["fine_label"]}
        linked.append(r)
    return linked


def load_rows(results: list[dict], condition: str | None = None) -> tuple[list[dict], list[str]]:
    """One row per judged and scored call, plus the ids of calls left out."""
    results = {r.get("original_call_id", r["call_id"]): r for r in results if r.get("condition") == condition}
    rows, left_out = [], []
    for path in sorted(PLANS_DIR.glob("*.json")):
        plan   = json.loads(path.read_text(encoding="utf-8"))
        result = results.get(plan["call_id"], {})
        if result.get("verdict") not in ("ok", "violation") or "score" not in result:
            left_out.append(plan["call_id"])
            continue
        rows.append({
            "call":       plan["call_id"],
            "condition":  condition or "original",
            "result":     result,
            "category":   plan["category"],
            "expected":   any(not v["corrected_in_call"] for v in plan["violations"]),
            "detected":   len(result["violations"] or []),
            "compliance": result["score"]["policy_compliance"],
            "expected_rules": set(plan["broken_rules"]),
            "found_rules":    {v["violated_policy"] for v in result["violations"] or []},
        })
    return rows, left_out


def summarise(name: str, rows: list[dict]) -> list:
    n = len(rows)
    if n == 0:
        return [name, 0, "-", "-", "-", "-"]
    return [name, n,
            f"{100 * sum(r['expected'] for r in rows) / n:.1f}",
            f"{100 * sum(r['detected'] > 0 for r in rows) / n:.1f}",
            f"{sum(r['detected'] for r in rows) / n:.2f}",
            f"{sum(r['compliance'] for r in rows) / n:.1f}"]


def summarise_scores(name: str, rows: list[dict]) -> list:
    n = len(rows)
    if n == 0:
        return [name, 0] + ["-"] * 6
    scores = [r["result"]["score"] for r in rows]
    grades = [s["grade"] for s in scores]
    return [name, n,
            f"{sum(s['policy_compliance'] for s in scores) / n:.1f}",
            f"{sum(s['issue_resolution']['score'] for s in scores) / n:.1f}",
            f"{sum(s['communication']['score'] for s in scores) / n:.1f}",
            f"{sum(s['final_score'] for s in scores) / n:.1f}",
            f"{sum(out_of_five(s['final_score']) for s in scores) / n:.2f}",
            "/".join(str(grades.count(g)) for g in "ABCD")]


def call_line(row: dict) -> dict:
    """All details of one call for the per-call CSV."""
    result, score = row["result"], row["result"]["score"]
    c, r, m = score["policy_compliance"], score["issue_resolution"]["score"], score["communication"]["score"]
    return {
        "call": row["call"], "condition": row["condition"], "category": row["category"],
        "true_intent": result["fine_label_expected"], "intent_used": result["fine_label_predicted"],
        "true_intent_used": result["fine_label_expected"] in result["fine_label_predicted"].split(", "),
        "verdict": result["verdict"], "violations": row["detected"],
        "expected_rules": " ".join(sorted(row["expected_rules"])),
        "found_rules": " ".join(sorted(row["found_rules"])),
        "compliance_100": c, "resolution_100": r, "communication_100": m,
        "compliance_points_of_50": round(0.5 * c, 1), "resolution_points_of_30": round(0.3 * r, 1),
        "communication_points_of_20": round(0.2 * m, 1),
        "final_100": score["final_score"], "grade": score["grade"],
        "compliance_5": out_of_five(c), "resolution_5": out_of_five(r), "communication_5": out_of_five(m),
        "overall_5": out_of_five(score["final_score"]),
    }


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    return (tp / (tp + fp) if tp + fp else 0.0,
            tp / (tp + fn) if tp + fn else 0.0,
            2 * tp / (2 * tp + fp + fn) if tp else 0.0)


def count_calls(rows: list[dict]) -> tuple[int, int, int]:
    """Correct, extra, missed calls."""
    return (sum(r["expected"] and r["detected"] > 0 for r in rows),
            sum(not r["expected"] and r["detected"] > 0 for r in rows),
            sum(r["expected"] and r["detected"] == 0 for r in rows))


def count_rules(rows: list[dict]) -> tuple[int, int, int]:
    """Correct, extra, missed rules, added up over all calls."""
    return (sum(len(r["found_rules"] & r["expected_rules"]) for r in rows),
            sum(len(r["found_rules"] - r["expected_rules"]) for r in rows),
            sum(len(r["expected_rules"] - r["found_rules"]) for r in rows))


def wilson(k: int, n: int, z: float = 1.96) -> str:
    """95% interval of a proportion; also valid at 0% and 100%."""
    if n == 0:
        return "-"
    p, d = k / n, 1 + z * z / n
    mid  = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{max(0, mid - half):.3f}-{min(1, mid + half):.3f}"


def bootstrap(rows: list[dict], repeats: int = 2000) -> list[str]:
    """95% intervals of rule-level P, R, F1. Resamples whole calls: rules of one call are related."""
    rng  = random.Random(0)
    runs = [precision_recall_f1(*count_rules(rng.choices(rows, k=len(rows)))) for _ in range(repeats)]
    out  = []
    for values in zip(*runs):
        values = sorted(values)
        out.append(f"{values[int(0.025 * repeats)]:.3f}-{values[int(0.975 * repeats) - 1]:.3f}")
    return out


def detection_table(rows: list[dict], intervals: bool = True) -> list[list]:
    """intervals=False for clean + noisy together: the same call twice is not two independent calls."""
    calls, rules = count_calls(rows), count_rules(rows)
    pc, rc, fc = precision_recall_f1(*calls)
    pr, rr, fr = precision_recall_f1(*rules)
    ip, ir, i_f = bootstrap(rows) if intervals else ("-",) * 3
    tp, fp, fn = calls
    cp, cr = (wilson(tp, tp + fp), wilson(tp, tp + fn)) if intervals else ("-", "-")
    return [["Level", "Correct", "Extra", "Missed", "Precision", "95% CI", "Recall", "95% CI", "F1", "95% CI"],
            ["Calls", *calls, f"{pc:.3f}", cp, f"{rc:.3f}", cr, f"{fc:.3f}", "-"],
            ["Rules", *rules, f"{pr:.3f}", ip, f"{rr:.3f}", ir, f"{fr:.3f}", i_f]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("../Data/results/judge_calls_64_true.json"))
    args = parser.parse_args()

    results = link_to_originals(json.loads(args.results.read_text(encoding="utf-8")))
    groups, missing = {}, []
    for condition in sorted({r.get("condition") for r in results}, key=str):
        groups[condition or "original"], left_out = load_rows(results, condition)
        missing += [f"{call}_{condition}" if condition else call for call in left_out]
    if len(groups) > 1:
        groups["all"] = [row for rows in groups.values() for row in rows]

    lines = []
    for group, rows in groups.items():
        by_category = [(c.capitalize(), [r for r in rows if r["category"] == c]) for c in CATEGORIES]
        by_category.append(("Overall", rows))
        tables = [[HEADER] + [summarise(*x) for x in by_category],
                  [SCORE_HEADER] + [summarise_scores(*x) for x in by_category],
                  detection_table(rows, intervals=group != "all") if rows else []]
        lines += [[f"{group} calls"]]
        for table in tables:
            lines += table + [[]]

    for line in lines:
        print(f"{line[0]:<16}" + "".join(f"{str(x):>21}" for x in line[1:]) if line else "")
    if missing:
        print(f"WARNING: {len(missing)} calls have no score and are left out: {', '.join(missing)}")

    out = args.results.with_name(args.results.stem + "_violation_table.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(lines)
    print(f"Saved: {out}")

    calls = [call_line(row) for group, rows in groups.items() if group != "all" for row in rows]
    if calls:
        out = args.results.with_name(args.results.stem + "_scores_per_call.csv")
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(calls[0]))
            writer.writeheader()
            writer.writerows(calls)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
