import joblib
import pandas as pd

bundle = joblib.load("models/classifier.joblib")
vec, model = bundle["vectoriser"], bundle["model"]

df = pd.read_csv("data/processed/hate_test.csv")
df["text"] = df["text"].fillna("")
df["pred"] = (model.predict_proba(vec.transform(df["text"]))[:, 1] > 0.5).astype(int)

neg = df[df["hate"] == 0]
print("Overall false positive rate on non-hateful comments:", round((neg["pred"] == 1).mean(), 3), "of", len(neg))