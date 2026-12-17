import pandas as pd
from router import route

val = pd.read_csv("data/processed/jigsaw_val.csv")
val["comment_text"] = val["comment_text"].fillna("")

found = []
for _, row in val.sample(frac=1, random_state=11).iterrows():
    r = route(row["comment_text"])
    if r["layer"] == "llm":
        found.append({"id": row["id"], "text": row["comment_text"], "truth": int(row["toxic"])})
    if len(found) == 20:
        break

pd.DataFrame(found).to_csv("data/processed/prompt_sample.csv", index=False)
print("Saved", len(found), "comments to data/processed/prompt_sample.csv")