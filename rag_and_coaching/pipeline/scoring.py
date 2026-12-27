"""
pipeline/scoring.py — gives each call its score: 50% compliance, 30% resolution, 20% communication.

It reads only the agent's turns and answers two questions: 
- was the problem solved (yes ~ 100 or no ~ 40)
- and how good was the communication (40, 70 or 100)
The code does the rest, so the same answers always give the same score.
"""
import json
import time

from pipeline.send_prompt import ask

def assess_quality(agent_turns: list[str], fine_label: str) -> dict:
    """Ask the LLM about resolution and communication. This is a separate judge from the policy one."""
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(agent_turns))
    prompt = (
        f"You are a banking call center QA evaluator.\n"
        f"Issue class: {fine_label}\n\n"
        f"Agent turns:\n{numbered}\n\n"
        f"Evaluate the agent on two dimensions:\n\n"
        f"1. RESOLUTION: Did the agent successfully resolve the customer's issue?\n"
        f"   Consider: did they take action, provide a solution, or give clear next steps?\n\n"
        f"2. COMMUNICATION: How was the agent's communication quality?\n"
        f"   Look for: dismissive language, lack of empathy, rude tone, "
        f"unhelpful responses, or unprofessional behavior.\n"
        f"   100 = professional, empathetic, clear\n"
        f"   70  = acceptable but could improve\n"
        f"   40  = dismissive, rude, or unprofessional\n\n"
        f"Reply ONLY in this JSON format:\n"
        f'{{"resolved": true or false, '
        f'"resolution_reason": "one sentence", '
        f'"communication_score": 40 or 70 or 100, '
        f'"communication_note": "one sentence"}}'
    )

    for attempt in range(1, 6):
        try:
            time.sleep(2.0)  # do not send requests too fast
            return _parse_quality(ask(prompt, temperature=0.2, max_tokens=200))
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            # A wrong key or no credit will not fix itself, so do not try again
            if attempt == 5 or (status and 400 <= status < 500 and status != 429):
                raise
            wait = min(60, 2 ** attempt * 5)
            print(f"  [LLM-Quality] {type(e).__name__}: {str(e)[:300]}\n     Retrying in {wait}s (attempt {attempt}/5)...", flush=True)
            time.sleep(wait)


def _parse_quality(raw: str) -> dict:
    """Read the judge's JSON. A bad reply raises an error: never guess a score."""
    parsed   = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    resolved = parsed.get("resolved")
    comm     = parsed.get("communication_score")
    if not isinstance(resolved, bool) or comm not in (40, 70, 100):
        raise ValueError(f"bad judge reply: {raw[:200]}")

    return {
        "resolution": {
            "resolved": resolved,
            "reason":   parsed.get("resolution_reason", ""),
            "score":    100 if resolved else 40,  
        },
        "communication": {
            "score": comm,
            "note":  parsed.get("communication_note", ""),
        },
    }

def compute_score(call_result: dict, agent_turns: list[str]) -> dict:
    """Turn the violations and the LLM answers into the final score (0-100) and a grade from A to D."""
    violations = call_result.get("violations") or []
    total_turns = len(agent_turns)
    # Every violation counts, even the same rule broken twice.
    ok_turns = max(0, total_turns - len(violations))
    policy_compliance = (ok_turns / total_turns * 100) if total_turns else 0.0

    fine_label = call_result.get("fine_label_predicted", "")
    quality = assess_quality(agent_turns, fine_label)
    resolution = quality["resolution"]
    communication = quality["communication"]

    final_score = (
        policy_compliance * 0.50
        + resolution["score"] * 0.30
        + communication["score"] * 0.20
    )

    if final_score >= 90:
        grade = "A"
    elif final_score >= 75:
        grade = "B"
    elif final_score >= 60:
        grade = "C"
    else:
        grade = "D"

    return {
        "call_id": call_result["call_id"],
        "policy_compliance": round(policy_compliance, 1),
        "issue_resolution": resolution,
        "communication": communication,
        "final_score": round(final_score, 1),
        "grade": grade,
    }
