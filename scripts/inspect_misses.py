import pandas as pd

v2 = pd.read_csv("data/processed/final_llm_results.csv")
sample = pd.read_csv("data/processed/final_llm_sample.csv")
merged = v2.merge(sample[["id", "text"]], on="id")

missed = merged[(merged["label"] == "not_toxic") & (merged["truth"] == 1)]
print("Toxic comments allowed by v2:", len(missed))
print(missed[["id", "label", "reason"]].to_string(index=False))