"""
Splits a call into parts when the customer changes the topic.

Example: a customer reports a stolen card, then asks about a card fee. Each part can then get
its own intent, policy search and evaluation.

Used only for the recorded call in ../Data/real_call/ , with min_words=8 and threshold=0.50.
main.py does not use this file, because each of the 128 calls has one topic.
"""
import numpy as np


def segment_transcript(
    turns: list[dict],
    embedder,
    min_words: int = 5,
    threshold: float = 0.40,
) -> list[dict]:
    """
    Compare each customer turn with the next one, and split where the meaning changes.

    One low similarity is not enough: two in a row are needed, so that a single odd sentence
    does not split the call. Turns shorter than min_words ("Yes, please") are ignored.
    Speakers must be written "Customer" and "Agent", with a capital letter.
    """
    meaningful_turns = [
        t for t in turns
        if t["speaker"] == "Customer" and len(t["text"].split()) >= min_words
    ]

    # Two similarities in a row need at least three turns
    if len(meaningful_turns) < 3:
        return _build_segments(turns, boundary_times=[], all_end=_last_time(turns))

    texts      = [t["text"] for t in meaningful_turns]
    embeddings = embedder.encode(texts, normalize_embeddings=True)  # (N, D) float32

    # The vectors are normalized, so the dot product is the cosine similarity
    sims = np.array([
        float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ])

    boundary_times: list[float] = []
    i = 0
    while i < len(sims) - 1:
        if sims[i] < threshold and sims[i + 1] < threshold:
            shift_turn_idx = i + 1
            boundary_times.append(meaningful_turns[shift_turn_idx]["start_time"])
            i += 2                          # the next similarity already belongs to this change
        else:
            i += 1

    return _build_segments(turns, boundary_times, all_end=_last_time(turns))


def _last_time(turns: list[dict]) -> float:
    """The time when the last turn ends (or starts, if the end is not known)."""
    times = [t.get("end_time", t["start_time"]) for t in turns]
    return max(times) if times else 0.0


def _build_segments(
    turns: list[dict],
    boundary_times: list[float],
    all_end: float,
) -> list[dict]:
    """Cut the call at each boundary time. Every turn stays, including the short ones."""
    boundaries = sorted(set(boundary_times))
    starts = [0.0] + boundaries
    ends   = boundaries + [all_end]

    segments: list[dict] = []

    for seg_id, (seg_start, seg_end) in enumerate(zip(starts, ends), start=1):
        if seg_id == len(starts):
            # No end limit here, or the last turn of the call could be lost
            seg_turns = [t for t in turns if t["start_time"] >= seg_start]
        else:
            seg_turns = [
                t for t in turns
                if seg_start <= t["start_time"] < seg_end
            ]

        customer_turns = [t["text"] for t in seg_turns if t["speaker"] == "Customer"]
        agent_turns    = [t["text"] for t in seg_turns if t["speaker"] == "Agent"]

        segments.append({
            "segment_id":     seg_id,
            "start_time":     seg_start,
            "end_time":       seg_end,
            "turns":          seg_turns,
            "customer_turns": customer_turns,
            "agent_turns":    agent_turns,
        })

    return segments


def print_segments(segments: list[dict]) -> None:
    """Show the parts as a small table, with the first customer sentence of each."""
    print(f"\n  {'Seg':>4}  {'Time range':>20}  {'Turns':>6}  First customer utterance")
    print("  " + "-" * 80)
    for seg in segments:
        time_range = f"{seg['start_time']:.1f}s - {seg['end_time']:.1f}s"
        n_turns    = len(seg["turns"])
        first_cust = seg["customer_turns"][0][:70] if seg["customer_turns"] else "(none)"
        print(f"  {seg['segment_id']:>4}  {time_range:>20}  {n_turns:>6}  \"{first_cust}\"")
    print()
