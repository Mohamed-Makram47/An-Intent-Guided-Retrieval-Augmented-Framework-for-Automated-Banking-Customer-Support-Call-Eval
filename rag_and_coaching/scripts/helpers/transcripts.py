"""
scripts/helpers/transcripts.py — loads the 64 reference transcripts from ../Data/transcripts/*.json.
They are not in the repository: download them from Figshare (see Data/README.md).
"""
import json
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
