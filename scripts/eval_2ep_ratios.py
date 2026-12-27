import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

val = pd.read_csv("data/processed/jigsaw_val.csv")
texts = val["comment_text"].fillna("").tolist()
y = val["toxic"].values


def score(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to("cuda").eval()
    probs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(texts), 128):
            enc = tok(texts[i:i + 128], truncation=True, max_length=128,
                      padding=True, return_tensors="pt").to("cuda")
            probs.extend(torch.softmax(model(**enc).logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.array(probs)


def best_cost(p, ratio):
    best = None
    for cut in np.arange(0.02, 0.95, 0.01):
        pred = (p > cut).astype(int)
        misses = int(((pred == 0) & (y == 1)).sum())
        flags = int(((pred == 1) & (y == 0)).sum())
        cost = ratio * misses + flags
        if best is None or cost < best[0]:
            best = (cost, round(cut, 2), misses, flags)
    return best


p1 = score("models/distilroberta_toxic")
p2 = score("models/distilroberta_toxic_2ep")

for ratio in [5, 10, 20]:
    c1 = best_cost(p1, ratio)
    c2 = best_cost(p2, ratio)
    print(f"ratio {ratio}:1  1ep cut={c1[1]} misses={c1[2]} flags={c1[3]} cost={c1[0]}  |  "
          f"2ep cut={c2[1]} misses={c2[2]} flags={c2[3]} cost={c2[0]}")