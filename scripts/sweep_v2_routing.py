import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

val = pd.read_csv("data/processed/jigsaw_val.csv")
val["comment_text"] = val["comment_text"].fillna("")
y = val["toxic"].values

v2 = joblib.load("models/classifier_v2.joblib")
X = hstack([v2["word"].transform(val["comment_text"]),
            v2["char"].transform(val["comment_text"])]).tocsr()
p = v2["model"].predict_proba(X)[:, 1]

rows = []
for low in [0.02, 0.05, 0.10]:
    for high in [0.50, 0.70, 0.90]:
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
