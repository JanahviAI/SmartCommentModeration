import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

val = pd.read_csv("data/processed/jigsaw_val.csv")
val["comment_text"] = val["comment_text"].fillna("")
y = val["toxic"].values

v1 = joblib.load("models/classifier.joblib")
v2 = joblib.load("models/classifier_v2.joblib")

p1 = v1["model"].predict_proba(v1["vectoriser"].transform(val["comment_text"]))[:, 1]
X2 = hstack([v2["word"].transform(val["comment_text"]),
             v2["char"].transform(val["comment_text"])]).tocsr()
p2 = v2["model"].predict_proba(X2)[:, 1]


def best_cost(p, ratio=10):
    """Lowest cost cutoff, where a miss costs `ratio` and a false flag costs 1."""
    best = None
    for cut in np.arange(0.02, 0.95, 0.01):
        pred = (p > cut).astype(int)
        misses = int(((pred == 0) & (y == 1)).sum())
        flags = int(((pred == 1) & (y == 0)).sum())
        cost = ratio * misses + flags
        if best is None or cost < best[0]:
            best = (cost, round(cut, 2), misses, flags)
    return best


for ratio in [5, 10, 20]:
    c1, cut1, m1, f1 = best_cost(p1, ratio)
    c2, cut2, m2, f2 = best_cost(p2, ratio)
    print(f"ratio {ratio}:1  v1 cut={cut1} misses={m1} flags={f1} cost={c1}  |  "
          f"v2 cut={cut2} misses={m2} flags={f2} cost={c2}")