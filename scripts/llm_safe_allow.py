import pandas as pd

res = pd.read_csv("data/processed/final_llm_results.csv")
sample = pd.read_csv("data/processed/final_llm_sample.csv")
df = res.merge(sample[["id", "text"]], on="id")

allow = df[df["label"] == "not_toxic"]
for thresh in [0.0, 0.85, 0.90, 0.95]:
    kept = allow[allow["confidence"] >= thresh]
    missed = int((kept["truth"] == 1).sum())
    pushed = len(allow) - len(kept)
    print(f"confidence >= {thresh}: allowed {len(kept)}, toxic still allowed {missed}, pushed to humans {pushed}")