"""
pipeline/evaluators/utterance_level.py — a second policy judge, only for experiments.

It judges each customer + agent exchange alone and then puts the results together. It cannot
know that the agent corrected a mistake later in the call, and it needs one LLM request per
exchange. That is why main.py uses call_level.py.
"""
from pipeline.evaluators.call_level import ask_judge


def evaluate(utterances: list[dict], fine_label: str, policies_text: str) -> dict:
    """
    Judge every exchange of one call.
    """
    exchanges = []
    current_customer_text = None
    for u in utterances:
        if u["speaker"].lower() == "customer":
            current_customer_text = u["text"]
        elif current_customer_text is not None:
            exchanges.append({"customer": current_customer_text, "agent": u["text"]})
            current_customer_text = None

    violations = []
    for i, exch in enumerate(exchanges):
        prompt = (
            f"You are a banking call center QA evaluator.\n"
            f"Issue class: {fine_label}\n\n"
            f"EXCHANGE:\nCustomer: \"{exch['customer']}\"\nAgent: \"{exch['agent']}\"\n\n"
            f"POLICIES:\n{policies_text}\n\n"
            f"Evaluate ONLY this single exchange. Did the agent violate any policy\n"
            f"in their response to this specific customer message?\n\n"
            f"Reply ONLY in this JSON format:\n"
            f'{{"verdict": "violation" or "ok", '
            f'"recovered": true or false, '
            f'"recovery_note": "one sentence or empty string", '
            f'"violations": [{{"turn": {i+1}, "violated_policy": "...", '
            f'"evidence": "...", "reason": "..."}}], '
            f'"overall_summary": "one sentence about the agent\'s overall performance"}}'
        )
        result = ask_judge(prompt)
        if result["verdict"] == "error":  
            return result
        violations += [{**v, "turn": i + 1} for v in result["violations"]]

    return {
        "verdict":         "violation" if violations else "ok",
        "recovered":       False,
        "recovery_note":   "",
        "violations":      violations,
        "overall_summary": f"Evaluated {len(exchanges)} exchanges. {len(violations)} violation(s) found.",
    }
