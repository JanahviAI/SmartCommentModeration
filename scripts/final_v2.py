import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import f1_score, precision_score, recall_score

test = pd.read_csv("data/processed/jigsaw_test.csv")
test["comment_text"] = test["comment_text"].fillna("")
y = test["toxic"].values

v1 = joblib.load("models/classifier.joblib")
v2 = joblib.load("models/classifier_v2.joblib")

p1 = v1["model"].predict_proba(v1["vectoriser"].transform(test["comment_text"]))[:, 1]
X2 = hstack([v2["word"].transform(test["comment_text"]),
             v2["char"].transform(test["comment_text"])]).tocsr()
p2 = v2["model"].predict_proba(X2)[:, 1]


def route_counts(p, low, high):
    allow, review = p < low, p > high
    llm = ~allow & ~review
    return {
        "auto_allowed_pct": round(allow.mean() * 100, 1),
        "llm_pct": round(llm.mean() * 100, 1),
        "human_pct": round(review.mean() * 100, 1),
        "misses": int((allow & (y == 1)).sum()),
        "flags": int((review & (y == 0)).sum()),
    }


print("v1 classifier at 0.5: F1", round(f1_score(y, (p1 > 0.5).astype(int)), 3),
      "precision", round(precision_score(y, (p1 > 0.5).astype(int)), 3),
      "recall", round(recall_score(y, (p1 > 0.5).astype(int)), 3))
print("v2 classifier at 0.10: F1", round(f1_score(y, (p2 > 0.10).astype(int)), 3),
      "precision", round(precision_score(y, (p2 > 0.10).astype(int)), 3),
      "recall", round(recall_score(y, (p2 > 0.10).astype(int)), 3))

print("v1 routing (0.02 / 0.70):", route_counts(p1, 0.02, 0.70))
print("v2 routing (0.02 / 0.90):", route_counts(p2, 0.02, 0.90))