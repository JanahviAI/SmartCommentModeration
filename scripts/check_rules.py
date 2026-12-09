import pandas as pd
from rules.rules import check_rules

df = pd.read_csv("data/processed/jigsaw_val.csv")
df["fired"] = df["comment_text"].fillna("").apply(check_rules)

print("Comments where at least one rule fired:", (df["fired"].str.len() > 0).sum())

for name in ["doxxing_email", "doxxing_phone", "spam_link", "all_caps_shout"]:
    hits = df[df["fired"].apply(lambda r: name in r)]
    if len(hits) == 0:
        print(f"{name}: 0 hits")
    else:
        print(f"{name}: {len(hits)} hits, {hits['toxic'].mean():.1%} toxic")