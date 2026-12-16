import pandas as pd

df = pd.read_csv("data/processed/jigsaw_val.csv")
df["comment_text"] = df["comment_text"].fillna("")

for term in ["shit disturber", "SVG"]:
    hits = df[df["comment_text"].str.contains(term, case=False, regex=False)]
    print(f"\n'{term}': {len(hits)} rows")
    print(hits[["id", "toxic"]].head(5).to_string(index=False))
    