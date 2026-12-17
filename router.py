import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from rules.rules import check_rules

LOW, HIGH = 0.02, 0.95
PATH = "models/distilroberta_toxic"
tok = AutoTokenizer.from_pretrained(PATH)
clf = AutoModelForSequenceClassification.from_pretrained(PATH).to("cuda").eval()


def _score(text: str) -> float:
    enc = tok([text], truncation=True, max_length=128, return_tensors="pt").to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = clf(**enc).logits.float()
    return float(torch.softmax(logits, dim=1)[0, 1])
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

    # Layer 3: ambiguous. The LLM may allow only when confident (>= 0.90).
    from llm.reviewer import review
    verdict = review(text)
    label = verdict.get("label", "uncertain")
    conf = float(verdict.get("confidence", 0))
    reason = verdict.get("reason", "")

    if label == "not_toxic" and conf >= 0.90:
        return {"action": "ALLOW", "layer": "llm", "reason": reason, "p_toxic": p}
    # Everything else, including toxic verdicts, uncertain verdicts, and low-confidence
    # allows, goes to a human. The LLM never publishes a comment it isn't sure about.
    return {"action": "REVIEW", "layer": "llm", "reason": reason, "p_toxic": p}