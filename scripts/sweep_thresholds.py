import pandas as pd

df = pd.read_csv("data/processed/jigsaw_val_probs.csv")
y = df["toxic"]
p = df["p_toxic"]
total_toxic= (y==1).sum()

rows=[]
for low in [0.02,0.05, 0.10, 0.15]:
    for high in [0.30, 0.50, 0.70]:
        allow=p<low
        review=p>high
        llm= ~allow & ~review

        missed = int((y[allow]==1).sum())
        clean_flagged = int((y[review]==0).sum())

        rows.append({
            "low": low,
            "high": high,
            "llm_pct": round(llm.mean() * 100, 1),
            "missed_toxic": missed,
            "miss_rate_pct": round(missed / total_toxic * 100, 2),
            "clean_flagged": clean_flagged
        })

print(pd.DataFrame(rows).to_string(index=False))

