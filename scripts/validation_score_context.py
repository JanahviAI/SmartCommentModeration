import pandas as pd
import llm.reviewer as rv

val = pd.read_csv("data/processed/jigsaw_val.csv")
val["comment_text"] = val["comment_text"].fillna("")
scores = pd.read_csv("data/processed/val_probs_transformer.csv")[["id", "p_toxic"]]
df = val.merge(scores, on="id")

# Uncertain band under the adopted thresholds, excluding comments used in the earlier prompt check
used = set(pd.read_csv("data/processed/prompt_sample.csv")["id"])
band = df[(df["p_toxic"] >= 0.02) & (df["p_toxic"] <= 0.95) & (~df["id"].isin(used))]
sample = band.sample(n=20, random_state=44)

CONTEXT = (
    "The comment may come with an automated estimate of how likely it is to be toxic. "
    "Treat the estimate as a weak hint only. Decide from the wording and meaning of the comment. "
    "If the estimate is high but the comment is not abusive toward anyone, answer not_toxic. "
    "If the estimate is low but the comment is clearly abusive, answer toxic.\n\n"
)

OLD_PROMPT = rv.PROMPT
NEW_PROMPT = OLD_PROMPT.replace("Reply with JSON only", CONTEXT + "Reply with JSON only", 1)


def run(prompt, version, items):
    rv.PROMPT = prompt
    rv.PROMPT_VERSION = version
    return [rv.review(t) for t in items]


plain = sample["comment_text"].tolist()
with_score = [f"[Automated estimate: {p:.0%} likely toxic]\n{t}"
              for t, p in zip(plain, sample["p_toxic"])]

old = run(OLD_PROMPT, "v2", plain)
new = run(NEW_PROMPT, "v3-score", with_score)


def counts(results):
    allowed_toxic = clean_to_humans = 0
    for truth, v in zip(sample["toxic"], results):
        allowed = v.get("label") == "not_toxic" and float(v.get("confidence", 0)) >= 0.90
        if allowed and truth == 1:
            allowed_toxic += 1
        if not allowed and truth == 0:
            clean_to_humans += 1
    return allowed_toxic, clean_to_humans


print("Toxic in sample:", int(sample["toxic"].sum()), "of", len(sample))
print("Current prompt:  toxic allowed / clean to humans =", counts(old))
print("Score context:   toxic allowed / clean to humans =", counts(new))