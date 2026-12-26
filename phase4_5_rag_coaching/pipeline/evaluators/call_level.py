"""
The LLM reads the whole call together with the rules found by the search, and lists the rules
the agent broke. It needs the whole call because an agent can make a mistake and correct it
later, and a corrected mistake is not a violation.
It gives only the violations. The score is calculated later, in scoring.py.
"""
import json
import time

from pipeline.send_prompt import ask

def build_prompt(utterances, fine_label, policies_text) -> str:
    conversation = "\n".join(
        f"[{i+1}] {u['speaker'].capitalize()}: \"{u['text']}\""
        for i, u in enumerate(utterances)
    )

    return (
        f"You are a banking compliance checker.\n"
        f"Issue class: {fine_label}\n\n"
        f"CONVERSATION:\n{conversation}\n\n"
        f"POLICIES:\n{policies_text}\n\n"
        f"Your task: Check if the agent violated any of the policies listed above.\n"
        f"For each violation found, return the exact policy rule code (e.g. cancel_transfer:R1 or baseline:B2).\n\n"
        f"Rules:\n"
        f"- ONLY flag violations of policies explicitly listed above\n"
        f"- Do NOT flag general customer service issues not covered by the policies\n"
        f"- If the agent made a mistake early but fully corrected it before the call ended, do NOT flag it\n\n"
        f"Reply ONLY in this JSON format:\n"
        f'{{"verdict": "violation" or "ok", '
        f'"recovered": true or false, '
        f'"recovery_note": "one sentence or empty string", '
        f'"violations": [{{"turn": 1, "violated_policy": "exact_rule_code e.g. cancel_transfer:R1", '
        f'"evidence": "exact quote from conversation", "reason": "one sentence"}}]}}'
    )


def evaluate(utterances, fine_label, policies_text):
    return ask_judge(build_prompt(utterances, fine_label, policies_text))


def ask_judge(prompt: str) -> dict:
    for attempt in range(1, 6):
        try:
            time.sleep(2.0)  # do not send requests too fast
            return _parse_reply(ask(prompt, temperature=0.1, max_tokens=500))
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status and 400 <= status < 500 and status not in (408, 429):
                raise
            error = f"{type(e).__name__}: {e}"
            if attempt < 5:
                wait = min(60, 2 ** attempt * 5)
                print(f"  [LLM-Judge] {error[:300]}\n     Retrying in {wait}s (attempt {attempt}/5)...", flush=True)
                time.sleep(wait)

    # Only this call failed: main.py reports it and goes on with the next one
    return {
        "verdict":         "error",
        "recovered":       False,
        "recovery_note":   "",
        "violations":      [],
        "overall_summary": error,
    }


def _parse_reply(raw: str) -> dict:
    """Read the judge's JSON. A bad reply raises an error, so the judge is asked again."""
    if "{" not in raw or "}" not in raw:
        raise ValueError(f"no complete JSON in reply: {raw[:200]!r}")
    parsed = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    if parsed.get("verdict") not in ("ok", "violation") or not isinstance(parsed.get("violations", []), list):
        raise ValueError(f"bad judge reply: {raw[:200]}")

    # Sometimes the judge says "ok" but still lists a mistake that the agent corrected.
    # Keep it in "corrected", so it is not lost but does not lower the score.
    violations = parsed.get("violations", [])
    corrected  = []
    if parsed["verdict"] == "ok":
        violations, corrected = [], violations

    return {
        "verdict":         parsed["verdict"],
        "recovered":       parsed.get("recovered", False),
        "recovery_note":   parsed.get("recovery_note", ""),
        "violations":      violations,
        "corrected":       corrected,
        "overall_summary": parsed.get("overall_summary", ""),
    }
