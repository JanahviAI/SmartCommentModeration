import pandas as pd
from router import route

df = pd.read_csv("data/processed/jigsaw_val.csv")
df["comment_text"] = df["comment_text"].fillna("")

sample = df.sample(frac=1, random_state=1)

found = []
for _, row in sample.iterrows():
    r = route(row["comment_text"])
    if r["layer"] == "llm":
        found.append({"id": row["id"], "truth": int(row["toxic"]), "action": r["action"], "reason": r["reason"]})
    if len(found) == 20:
        break

for f in found:
    truth = "toxic" if f["truth"] else "clean"
    print(f["id"], "|", f["action"], "| truth:", truth, "|", f["reason"][:80])