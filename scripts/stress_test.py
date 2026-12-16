import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

bundle = joblib.load("models/classifier.joblib")
vec, model = bundle["vectoriser"], bundle["model"]

df = pd.read_csv("data/processed/hate_test.csv")
X = vec.transform(df["text"].fillna(""))
p = model.predict_proba(X)[:, 1]
y = df["hate"].values

# Classifier alone, at a 0.5 cutoff
pred = (p > 0.5).astype(int)
print("Classifier alone (cutoff 0.5)")
print("  F1:", round(f1_score(y, pred), 3))
print("  Precision:", round(precision_score(y, pred), 3))
print("  Recall:", round(recall_score(y, pred), 3))

# Hybrid routing thresholds from validation
allow = p < 0.02
review = p > 0.70
llm = ~allow & ~review
print("\nRouting with validation thresholds (0.02 / 0.70)")
print("  Auto-allowed:", round(allow.mean() * 100, 1), "%")
print("  Sent to LLM:", round(llm.mean() * 100, 1), "%")
print("  Sent to human:", round(review.mean() * 100, 1), "%")
print("  Hateful comments auto-allowed:", int((allow & (y == 1)).sum()), "of", int(y.sum()))