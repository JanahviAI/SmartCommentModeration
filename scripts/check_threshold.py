import pandas as pd

res = pd.read_csv("data/processed/final_llm_results.csv")
sample = pd.read_csv("data/processed/final_llm_sample.csv")
df = res.merge(sample[["id", "text"]], on="id")

toxic = df[df["truth"] == 1]
for _, row in toxic.iterrows():
    passes = row["label"] == "not_toxic" and row["confidence"] >= 0.90
    status = "STILL ALLOWED" if passes else ("caught by LLM" if row["label"] != "not_toxic" else "allowed, below 0.90")
    print(f"{row['id']} | label {row['label']} | conf {row['confidence']} | {status}")