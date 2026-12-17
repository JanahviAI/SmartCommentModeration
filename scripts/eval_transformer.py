import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

PATH = "models/distilroberta_toxic"
tok = AutoTokenizer.from_pretrained(PATH)
model = AutoModelForSequenceClassification.from_pretrained(PATH).to("cuda").eval()

val = pd.read_csv("data/processed/jigsaw_val.csv")
texts = val["comment_text"].fillna("").tolist()
y = val["toxic"].values

probs = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for i in range(0, len(texts), 128):
        enc = tok(texts[i:i + 128], truncation=True, max_length=128,
                  padding=True, return_tensors="pt").to("cuda")
        logits = model(**enc).logits.float()
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
p = np.array(probs)

pd.DataFrame({"id": val["id"], "toxic": y, "p_toxic": p}).to_csv(
    "data/processed/val_probs_transformer.csv", index=False)

best = None
for cut in np.arange(0.02, 0.95, 0.01):
    pred = (p > cut).astype(int)
    misses = int(((pred == 0) & (y == 1)).sum())
    flags = int(((pred == 1) & (y == 0)).sum())
    cost = 10 * misses + flags
    if best is None or cost < best[0]:
        best = (cost, round(cut, 2), misses, flags)

print(f"Transformer (10:1): cost={best[0]} cut={best[1]} misses={best[2]} flags={best[3]}")
print("v2 for comparison:  cost=3208 cut=0.09 misses=133 flags=1878")