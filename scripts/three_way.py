import time
import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
import llm.reviewer as rv
from router import route

bundle = joblib.load("models/classifier.joblib")
vec, model = bundle["vectoriser"], bundle["model"]

df = pd.read_csv("data/processed/jigsaw_val.csv").sample(n=100, random_state=7)
df["comment_text"] = df["comment_text"].fillna("")
y = df["toxic"].values
texts = df["comment_text"].tolist()


def report(name, pred, secs, calls):
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    print(f"{name}: F1={f1_score(y, pred):.3f} precision={precision_score(y, pred):.3f} "
          f"recall={recall_score(y, pred):.3f} FP={fp} FN={fn} "
          f"fresh_LLM_calls={calls} sec/comment={secs / len(y):.4f}")


# Arm 1: classifier only, single cutoff at 0.5
t = time.time()
p = model.predict_proba(vec.transform(texts))[:, 1]
report("Classifier only", (p > 0.5).astype(int), time.time() - t, 0)

# Arm 2: hybrid router. Run before the LLM-only arm so its call count is not hidden by the cache.
before = rv._calls_made
t = time.time()
hyb = [1 if route(x)["action"] == "REVIEW" else 0 for x in texts]
report("Hybrid", pd.Series(hyb).values, time.time() - t, rv._calls_made - before)

# Arm 3: LLM on every comment. Uncertain counts as flagged, since a human reviews it.
before = rv._calls_made
t = time.time()
llm_pred = []
for x in texts:
    v = rv.review(x)
    llm_pred.append(1 if v["label"] in ("toxic", "uncertain") else 0)
report("LLM only", pd.Series(llm_pred).values, time.time() - t, rv._calls_made - before)