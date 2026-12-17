import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

PATH = "models/distilroberta_toxic"
tok = AutoTokenizer.from_pretrained(PATH)
model = AutoModelForSequenceClassification.from_pretrained(PATH).to("cuda").eval()

test = pd.read_csv("data/processed/jigsaw_test.csv")
texts = test["comment_text"].fillna("").tolist()
y = test["toxic"].values

probs = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for i in range(0, len(texts), 128):
        enc = tok(texts[i:i + 128], truncation=True, max_length=128,
                  padding=True, return_tensors="pt").to("cuda")
        probs.extend(torch.softmax(model(**enc).logits.float(), dim=1)[:, 1].cpu().numpy())
p = np.array(probs)

# Classifier alone at the cutoff chosen on validation (0.11)
pred = (p > 0.11).astype(int)
print("Transformer alone (cutoff 0.11): F1", round(f1_score(y, pred), 3),
      "precision", round(precision_score(y, pred), 3),
      "recall", round(recall_score(y, pred), 3))

# Routing with the thresholds chosen on validation (0.02 / 0.95)
allow, review = p < 0.02, p > 0.95
llm = ~allow & ~review
print("Routing (0.02 / 0.95):",
      "auto-allowed", round(allow.mean() * 100, 1), "%,",
      "LLM", round(llm.mean() * 100, 1), "%,",
      "human", round(review.mean() * 100, 1), "%,",
      "toxic published", int((allow & (y == 1)).sum()), "of", int(y.sum()),
      "clean flagged", int((review & (y == 0)).sum()))
