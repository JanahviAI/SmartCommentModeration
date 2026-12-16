import pandas as pd
import joblib

bundle = joblib.load("models/classifier.joblib")
vec, model = bundle["vectoriser"], bundle["model"]

df = pd.read_csv("data/processed/hate_test.csv")
df["text"] = df["text"].fillna("")
p = model.predict_proba(vec.transform(df["text"]))[:, 1]
df["pred"] = (p > 0.5).astype(int)

groups = ["target_race", "target_religion", "target_origin", "target_gender",
          "target_sexuality", "target_age", "target_disability", "target_politics"]

# Force each group column to clean True/False values
for g in groups:
    df[g] = df[g].astype(str).str.lower() == "true"

identity = df[groups].any(axis=1)

def fpr(mask):
    sub = df[mask & (df["hate"] == 0)]
    return round(float((sub["pred"] == 1).mean()), 3), len(sub)

print("False positive rate on non-hateful comments")
print("  Identity-related:", fpr(identity))
print("  Not identity-related:", fpr(~identity))
for g in groups:
    print(f"  {g}:", fpr(df[g]))