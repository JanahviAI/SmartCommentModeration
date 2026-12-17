import numpy as np
import pandas as pd

val = pd.read_csv("data/processed/val_probs_transformer.csv")
y = val["toxic"].values
p = val["p_toxic"].values

rows = []
for low in [0.02, 0.05, 0.10, 0.15]:
    for high in [0.50, 0.70, 0.90, 0.95]:
        allow = p < low
        review = p > high
        llm = ~allow & ~review
        misses = int((allow & (y == 1)).sum())
        flags = int((review & (y == 0)).sum())
        rows.append({
            "low": low, "high": high,
            "llm_pct": round(llm.mean() * 100, 1),
            "misses": misses,
            "flags": flags,
            "cost_10to1": 10 * misses + flags,
        })

print(pd.DataFrame(rows).sort_values("cost_10to1").to_string(index=False))