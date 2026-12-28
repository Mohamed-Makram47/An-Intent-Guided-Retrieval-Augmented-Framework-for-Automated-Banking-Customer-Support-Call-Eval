"""
scripts/helpers/transcripts.py — loads the 64 reference transcripts from ../Data/transcripts/*.json.
They are not in the repository: download them from Google Drive (see Data/README.md).
"""
import json
import re
from collections import Counter
from pathlib import Path

_TRANSCRIPT_DIR = Path(__file__).resolve().parents[3] / "Data" / "transcripts"
_GROUND_TRUTH_DIR = Path(__file__).resolve().parents[2] / "ground_truth"


def _load() -> list[dict]:
    if not _TRANSCRIPT_DIR.exists() or not _TRANSCRIPT_DIR.is_dir():
        print(f"[transcripts] ERROR: directory not found: {_TRANSCRIPT_DIR}")
        return []

    files = sorted(_TRANSCRIPT_DIR.glob("*.json"))
    if not files:
        print(f"[transcripts] ERROR: no .json files found in {_TRANSCRIPT_DIR}")
        return []

    loaded = []
    for f in files:
        try:
            t = json.loads(f.read_text(encoding="utf-8"))
            # backwards-compatible aliases for existing pipeline code
            # the exact intent is in ground_truth/; some transcripts only have a broader label
            truth = json.loads((_GROUND_TRUTH_DIR / f"{t['call_id']}.json").read_text(encoding="utf-8"))
            t["fine_label"] = truth["intent"]
            t["utterances"] = t["transcript"]
            loaded.append(t)
        except Exception as exc:
            print(f"[transcripts] WARNING: could not load {f.name}: {exc}")

    counts = Counter(t["quality_level"] for t in loaded)
    noise  = sum(1 for t in loaded if t.get("noise_injected"))
    print(
        f"[transcripts] Loaded {len(loaded)} transcripts | "
        + " | ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        + f" | noise: {noise}"
    )
    return loaded


TRANSCRIPTS: list[dict] = _load()


def load_calls() -> list[dict]:
    """Return the 64 calls loaded from ../Data/transcripts/."""
    return TRANSCRIPTS


_TRANSCRIBED_FILE = (Path(__file__).resolve().parents[2] / "input"
                     / "transcribed_calls_128_with_predicted_intents.json")


def _words(turns: list[dict]) -> set[str]:
    return set(re.findall(r"[a-z]+", " ".join(t["text"] for t in turns).lower()))


def load_transcribed_calls() -> list[dict]:
    """
    Return the 128 speech-to-text calls: the 64 calls, once from clean and once from noisy audio.

    The file has no call_id, so each record is linked to the original call that shares
    the most words with it. Any unclear link stops the program.
    """
    originals = {c["call_id"]: (_words(c["transcript"]), c) for c in TRANSCRIPTS}
    calls     = []
    for record in json.loads(_TRANSCRIBED_FILE.read_text(encoding="utf-8")):
        words  = _words(record["transcript"])
        ranked = sorted(((len(words & w) / len(words | w), call_id)
                         for call_id, (w, _) in originals.items()), reverse=True)
        (best, call_id), (second, _) = ranked[:2]
        if best < 0.5 or best - second < 0.2:
            raise ValueError(f"{record['record_id']}: no clear original call ({best:.2f} vs {second:.2f})")
        calls.append({
            "call_id":           f"{call_id}_{record['condition']}",
            "original_call_id":  call_id,
            "record_id":         record["record_id"],
            "condition":         record["condition"],
            "fine_label":        originals[call_id][1]["fine_label"],
            "predicted_intents": record["predicted_intents"],
            # The file says "Agent"/"Customer"; the pipeline compares with lower case
            "utterances":        [{"speaker": t["speaker"].lower(), "text": t["text"]}
                                  for t in record["transcript"]],
        })
    if len({c["call_id"] for c in calls}) != len(calls):
        raise ValueError("two records are linked to the same original call and condition")
    return calls
