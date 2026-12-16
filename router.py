import joblib
from rules.rules import check_rules

LOW = 0.02   # below this: allow automatically
HIGH = 0.70  # above this: send to a human

bundle = joblib.load("models/classifier.joblib")
vec = bundle["vectoriser"]
model = bundle["model"]


def route(text: str) -> dict:
    """Decide what happens to one comment. Returns the action, the layer, and the reason."""
    text = text or ""

    # Layer 1: rules. Matches go to a human; rules never auto-penalize.
    fired = check_rules(text)
    if fired:
        return {"action": "REVIEW", "layer": "rules", "reason": fired, "p_toxic": None}

    # Layer 2: classifier. Clear cases are decided here.
    p = float(model.predict_proba(vec.transform([text]))[0, 1])
    if p < LOW:
        return {"action": "ALLOW", "layer": "classifier", "reason": None, "p_toxic": p}
    if p > HIGH:
        return {"action": "REVIEW", "layer": "classifier", "reason": None, "p_toxic": p}

        # Layer 3: ambiguous. Ask the LLM reviewer.
    from llm.reviewer import review
    verdict = review(text)
    if verdict["label"] == "not_toxic" and verdict.get("confidence", 0) >= 0.8:
        return {"action": "ALLOW", "layer": "llm", "reason": verdict["reason"], "p_toxic": p}
    if verdict["label"] == "toxic" and verdict.get("confidence", 0) >= 0.8:
        return {"action": "REVIEW", "layer": "llm", "reason": verdict["reason"], "p_toxic": p}
    # Anything uncertain or low-confidence goes to a human
    return {"action": "REVIEW", "layer": "llm", "reason": verdict["reason"], "p_toxic": p}