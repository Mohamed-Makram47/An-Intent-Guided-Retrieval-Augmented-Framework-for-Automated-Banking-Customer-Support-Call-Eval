"""
Table 10: did the judge find the mistakes that were planted in the 64 calls?

It compares the saved judge results with the planted mistakes in ground_truth/.
A mistake that the agent corrected during the call is not counted. No API calls.

    python scripts/evaluation/violation_table.py
"""
import csv
import json
from pathlib import Path

GROUND_TRUTH_DIR = Path("ground_truth")
RESULTS_PATH     = Path("output/judge_calls_64_true.json")
TABLE_PATH       = Path("output/judge_calls_64_true_violation_table.csv")
CATEGORIES       = ["good", "bad", "incomplete", "ambiguous", "recovery"]
HEADER           = ["Category", "Calls (N)", "Expected (%)", "Detected (%)", "Mean detected", "Mean compliance (%)"]


def load_rows() -> list[dict]:
    """One row per call. Stops if a call has no judge result."""
    results = {r["call_id"]: r for r in json.loads(RESULTS_PATH.read_text(encoding="utf-8"))}
    rows = []
    for path in sorted(GROUND_TRUTH_DIR.glob("*.json")):
        truth  = json.loads(path.read_text(encoding="utf-8"))
        result = results.get(truth["call_id"], {})
        if result.get("verdict") not in ("ok", "violation") or "score" not in result:
            raise ValueError(f"{truth['call_id']}: no judge result in {RESULTS_PATH}")
        rows.append({
            "category":   truth["category"],
            "expected":   any(not v["corrected_in_call"] for v in truth["violations"]),
            "detected":   len(result["violations"] or []),
            "compliance": result["score"]["policy_compliance"],
        })
    return rows


def summarise(name: str, rows: list[dict]) -> list:
    n = len(rows)
    return [name, n,
            f"{100 * sum(r['expected'] for r in rows) / n:.1f}",
            f"{100 * sum(r['detected'] > 0 for r in rows) / n:.1f}",
            f"{sum(r['detected'] for r in rows) / n:.2f}",
            f"{sum(r['compliance'] for r in rows) / n:.1f}"]


def main():
    rows  = load_rows()
    table = [HEADER]
    table += [summarise(c.capitalize(), [r for r in rows if r["category"] == c]) for c in CATEGORIES]
    table.append(summarise("Overall", rows))

    for line in table:
        print(f"{line[0]:<12}" + "".join(f"{str(x):>21}" for x in line[1:]))
    with TABLE_PATH.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(table)
    print(f"\nSaved: {TABLE_PATH}")


if __name__ == "__main__":
    main()
