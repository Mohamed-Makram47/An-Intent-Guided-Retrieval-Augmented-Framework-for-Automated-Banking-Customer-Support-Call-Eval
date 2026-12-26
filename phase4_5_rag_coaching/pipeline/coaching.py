"""
pipeline/coaching.py — writes the feedback an agent gets after a call.
"""
import json
import time


from pipeline.send_prompt import ask


def generate_coaching_report(call_result: dict) -> dict:
    """Ask the LLM for strengths, improvements and a better version of each wrong answer."""
    fine_label      = call_result["fine_label_predicted"]
    overall_summary = call_result.get("overall_summary", "")
    violations      = call_result.get("violations", [])

    if violations:
        violation_lines = []
        for v in violations:
            violation_lines.append(
                f'- Turn {v.get("turn", "?")} : "{v.get("evidence", "")}"\n'
                f'  Policy  : {v.get("violated_policy", "")}\n'
                f'  Reason  : {v.get("reason", "")}'
            )
        violation_text = "\n".join(violation_lines)
    else:
        violation_text = "- (none)"

    score = call_result.get("score") or {}
    policy_compliance = score.get("policy_compliance", "N/A")
    resolution_score = score.get("issue_resolution", {}).get("score", "N/A")
    resolution_reason = score.get("issue_resolution", {}).get("reason", "")
    comm_score = score.get("communication", {}).get("score", "N/A")
    comm_note = score.get("communication", {}).get("note", "")
    final_score = score.get("final_score", "N/A")
    grade = score.get("grade", "N/A")

    recovered = call_result.get("recovered", False)
    recovery_note = call_result.get("recovery_note", "")

    recovery_addition = ""
    if recovered:
        recovery_addition = f"\n- Note: Agent recovered from an earlier mistake.\n    {recovery_note}"

    prompt = (
        f"You are a banking call center coach.\n\n"
        f"Issue class: {fine_label}\n\n"
        f"PERFORMANCE SCORES:\n"
        f"- Final Grade: {grade} ({final_score}/100)\n"
        f"- Policy Compliance: {policy_compliance}%\n"
        f"- Resolution: {resolution_score} — {resolution_reason}\n"
        f"- Communication: {comm_score} — {comm_note}"
        f"{recovery_addition}\n\n"
        f"VIOLATIONS:\n"
        f"{violation_text}\n\n"
        f"Write a coaching report with exactly these three sections:\n"
        f"1. STRENGTHS: 2-3 bullet points of what the agent did well\n"
        f"2. IMPROVEMENTS: 2-3 bullet points of specific behaviors to fix\n"
        f"3. REPHRASING: For each violation, rewrite a better agent response\n\n"
        f"Reply ONLY in this JSON format:\n"
        f'{{"strengths": ["...", "..."], "improvements": ["...", "..."], '
        f'"rephrasing": [{{"original": "...", "better": "..."}}]}}'
    )

    for attempt in range(1, 6):
        try:
            time.sleep(2.0)  # do not send requests too fast
            parsed = _parse_report(ask(prompt, temperature=0.3, max_tokens=600))
            break
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            # A wrong key or no credit will not fix itself, so do not try again
            if attempt == 5 or (status and 400 <= status < 500 and status not in (408, 429)):
                raise
            wait = min(60, 2 ** attempt * 5)
            print(f"  [LLM-Coaching] {type(e).__name__}: {str(e)[:300]}\n     Retrying in {wait}s (attempt {attempt}/5)...", flush=True)
            time.sleep(wait)

    return {
        "call_id":              call_result["call_id"],
        "fine_label_predicted": fine_label,
        "recovered":            recovered,
        "recovery_note":        recovery_note,
        "verdict":              call_result.get("verdict"),
        "violations_count":     len(violations),
        "strengths":            parsed.get("strengths", []),
        "improvements":         parsed.get("improvements", []),
        "rephrasing":           parsed.get("rephrasing", []),
    }


def _parse_report(raw: str) -> dict:
    """Read the coach's JSON. A bad reply raises an error, so the coach is asked again."""
    parsed = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    if not all(isinstance(parsed.get(k), list) for k in ("strengths", "improvements", "rephrasing")):
        raise ValueError(f"bad coaching reply: {raw[:200]}")
    return parsed
