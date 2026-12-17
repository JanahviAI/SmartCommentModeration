import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

val = pd.read_csv("data/processed/jigsaw_val.csv")
val["comment_text"] = val["comment_text"].fillna("")
y = val["toxic"].values

v1 = joblib.load("models/classifier.joblib")
v2 = joblib.load("models/classifier_v2.joblib")

p1 = v1["model"].predict_proba(v1["vectoriser"].transform(val["comment_text"]))[:, 1]
X2 = __import__("scipy.sparse", fromlist=["hstack"]).hstack([
    v2["word"].transform(val["comment_text"]),
    v2["char"].transform(val["comment_text"]),
]).tocsr()
p2 = v2["model"].predict_proba(X2)[:, 1]


def summarize(name, p, cut):
    pred = (p > cut).astype(int)
    misses = int(((pred == 0) & (y == 1)).sum())
    flags = int(((pred == 1) & (y == 0)).sum())
    print(f"{name} cutoff={cut}: F1={f1_score(y, pred):.3f} precision={precision_score(y, pred):.3f} "
          f"recall={recall_score(y, pred):.3f} misses={misses} flags={flags}")


summarize("v1", p1, 0.5)
summarize("v2", p2, 0.10)