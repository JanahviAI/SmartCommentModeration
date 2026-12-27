import pandas as pd
import llm.reviewer as rv

sample = pd.read_csv("data/processed/test_llm_sample.csv")
sample["text"] = sample["text"].fillna("")

rows = []
for _, row in sample.iterrows():
    v = rv.review(row["text"])
    label = v.get("label", "uncertain")
    conf = float(v.get("confidence", 0))
    # Same rule as the router: the LLM may allow only if not toxic at 0.90 or higher
    allowed = label == "not_toxic" and conf >= 0.90
    rows.append({"id": row["id"], "truth": row["truth"], "label": label,
                 "confidence": conf, "allowed": allowed, "reason": v.get("reason", "")})

out = pd.DataFrame(rows)
out.to_csv("data/processed/test_llm_results.csv", index=False)

toxic_allowed = int((out["allowed"] & (out["truth"] == 1)).sum())
clean_to_human = int((~out["allowed"] & (out["truth"] == 0)).sum())
print("Comments:", len(out), "| toxic in sample:", int(out["truth"].sum()))
print("Toxic comments allowed by LLM:", toxic_allowed, "of", int(out["truth"].sum()))
print("Clean comments sent to humans:", clean_to_human, "of", int((out["truth"] == 0).sum()))