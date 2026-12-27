import pandas as pd
from router import route

test = pd.read_csv("data/processed/jigsaw_test.csv")
test["comment_text"] = test["comment_text"].fillna("")

found = []
for _, row in test.sample(frac=1, random_state=33).iterrows():
    r = route(row["comment_text"])
    if r["layer"] == "llm":
        found.append({"id": row["id"], "text": row["comment_text"], "truth": int(row["toxic"])})
    if len(found) == 150:
        break

out = pd.DataFrame(found)
out.to_csv("data/processed/test_llm_sample.csv", index=False)
print("Saved", len(out), "comments")
print("Toxic in sample:", int(out["truth"].sum()))