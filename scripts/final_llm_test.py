import pandas as pd
import llm.reviewer as rv

sample = pd.read_csv("data/processed/final_llm_sample.csv")
sample["text"] = sample["text"].fillna("")

rows = []
for _, row in sample.iterrows():
    v = rv.review(row["text"])
    rows.append({"id": row["id"], "truth": row["truth"], "label": v["label"],
                 "confidence": v.get("confidence", 0), "reason": v.get("reason", "")})

out = pd.DataFrame(rows)
out.to_csv("data/processed/final_llm_results.csv", index=False)

allowed_toxic = out[(out["label"] == "not_toxic") & (out["truth"] == 1)]
flagged_clean = out[(out["label"] != "not_toxic") & (out["truth"] == 0)]
print("Comments:", len(out))
print("Toxic comments the LLM allowed:", len(allowed_toxic), "of", int(out["truth"].sum()))
print("Clean comments sent to humans:", len(flagged_clean), "of", int((out["truth"] == 0).sum()))
print("Results saved to data/processed/final_llm_results.csv")