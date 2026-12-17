import joblib
from scipy.sparse import hstack
from rules.rules import check_rules

LOW = 0.02   # placeholder, replaced below
HIGH = 0.70

bundle = joblib.load("models/classifier_v2.joblib")
word, char, model = bundle["word"], bundle["char"], bundle["model"]
CUTOFF = 0.10  # chosen on validation with a 10:1 miss-to-flag cost ratio


def _score(text: str) -> float:
    X = hstack([word.transform([text]), char.transform([text])]).tocsr()
    return float(model.predict_proba(X)[0, 1])


def route(text: str) -> dict:
    """Decide what happens to one comment. Returns the action, the layer, and the reason."""
    text = text or ""

    # Layer 1: rules. Matches go to a human; rules never auto-penalize.
    fired = check_rules(text)
    if fired:
        return {"action": "REVIEW", "layer": "rules", "reason": fired, "p_toxic": None}

    # Layer 2: classifier v2. Below the cutoff is allowed; far above it goes to a human.
    p = _score(text)
    if p < 0.02:
        return {"action": "ALLOW", "layer": "classifier", "reason": None, "p_toxic": p}
    if p > HIGH:
        return {"action": "REVIEW", "layer": "classifier", "reason": None, "p_toxic": p}
    
    # Layer 3: ambiguous, sent to the LLM
    from llm.reviewer import review
    verdict = review(text)
    if verdict["label"] == "not_toxic" and verdict.get("confidence", 0) >= 0.8:
        return {"action": "ALLOW", "layer": "llm", "reason": verdict["reason"], "p_toxic": p}
    if verdict["label"] == "toxic" and verdict.get("confidence", 0) >= 0.8:
        return {"action": "REVIEW", "layer": "llm", "reason": verdict["reason"], "p_toxic": p}
    # Anything uncertain or low-confidence goes to a human
    return {"action": "REVIEW", "layer": "llm", "reason": verdict["reason"], "p_toxic": p}