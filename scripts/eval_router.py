import pandas as pd
from router import route

df = pd.read_csv("data/processed/jigsaw_val.csv")
df["comment_text"] = df["comment_text"].fillna("")

results = df["comment_text"].apply(route)
df["action"] = results.apply(lambda r: r["action"])

print(df["action"].value_counts())

allowed = df[df["action"] == "ALLOW"]
print("\nToxic comments auto-allowed (missed):", int(allowed["toxic"].sum()))
print("Clean comments sent to review:", int(((df["action"] == "REVIEW") & (df["toxic"] == 0)).sum()))
print("Comments sent to LLM:", round((df["action"] == "LLM").mean() * 100, 1), "%")