import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

bundle = joblib.load("models/classifier.joblib")
vec, model = bundle["vectoriser"], bundle["model"]

df = pd.read_csv("data/processed/jigsaw_test.csv")
df["comment_text"] = df["comment_text"].fillna("")
y = df["toxic"].values
p = model.predict_proba(vec.transform(df["comment_text"]))[:, 1]

pred = (p > 0.5).astype(int)
print("Classifier alone on test split (cutoff 0.5)")
print("  F1:", round(f1_score(y, pred), 3))
print("  Precision:", round(precision_score(y, pred), 3))
print("  Recall:", round(recall_score(y, pred), 3))

# Routing with the validation thresholds, no LLM calls: LLM-routed comments count as not flagged
allow = p < 0.02
review = p > 0.70
llm = ~allow & ~review
print("\nRouting (0.02 / 0.70), LLM comments not counted as flagged")
print("  Auto-allowed:", round(allow.mean() * 100, 1), "%")
print("  Sent to LLM:", round(llm.mean() * 100, 1), "%")
print("  Sent to human:", round(review.mean() * 100, 1), "%")
print("  Toxic auto-allowed (missed):", int((allow & (y == 1)).sum()), "of", int(y.sum()))