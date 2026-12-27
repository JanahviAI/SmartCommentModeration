import pandas as pd

df = pd.read_csv("data/processed/hate_test_scores.csv")
raw = pd.read_csv("data/processed/hate_test.csv")
groups = ["target_race", "target_religion", "target_origin", "target_gender",
          "target_sexuality", "target_age", "target_disability", "target_politics"]
for g in groups:
    df[g] = raw[g].astype(bool).values

neg = df[df["hate"] == 0]


def cut_for_fpr(p, target=0.30):
    # lowest cutoff whose overall false positive rate is at or below the target
    for c in [x / 100 for x in range(1, 100)]:
        if (p[neg.index] > c).mean() <= target:
            return c
    return 0.99


for name, col in [("v2", "p_v2"), ("transformer", "p_transformer")]:
    c = cut_for_fpr(neg[col])
    gaps = []
    for g in groups:
        sub = neg[neg[g]]
        if len(sub) >= 100:
            gaps.append((g, round((sub[col] > c).mean(), 3)))
    rates = [r for _, r in gaps]
    print(f"{name} at matched FPR 30%: cutoff={c}, group rates={gaps}, spread={round(max(rates)-min(rates),3)}")