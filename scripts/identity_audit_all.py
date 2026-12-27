import pandas as pd

# Scores saved by cross_dataset_all.py, plus the identity columns from the original test split
scores = pd.read_csv("data/processed/hate_test_scores.csv")
raw = pd.read_csv("data/processed/hate_test.csv")
df = scores.copy()
df["text"] = df["text"].fillna("")
for col in ["target_race", "target_religion", "target_origin", "target_gender",
            "target_sexuality", "target_age", "target_disability", "target_politics"]:
    df[col] = raw[col].astype(bool).values

groups = ["target_race", "target_religion", "target_origin", "target_gender",
          "target_sexuality", "target_age", "target_disability", "target_politics"]
neg = df[df["hate"] == 0]


def fpr(frame, col, cut):
    flagged = (frame[col] > cut).astype(int)
    return round(float(flagged.mean()), 3), len(frame)


print("Overall false positive rate on non-hateful comments")
print("  v2 (cutoff 0.10):", fpr(neg, "p_v2", 0.10))
print("  transformer (cutoff 0.11):", fpr(neg, "p_transformer", 0.11))
print()
print("Per group (v2 / transformer), non-hateful comments only")
for g in groups:
    sub = neg[neg[g]]
    if len(sub) == 0:
        continue
    print(f"  {g}: v2={fpr(sub, 'p_v2', 0.10)[0]} transformer={fpr(sub, 'p_transformer', 0.11)[0]} (n={len(sub)})")