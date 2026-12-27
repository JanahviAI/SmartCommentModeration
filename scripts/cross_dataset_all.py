import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

test = pd.read_csv("data/processed/hate_test.csv")
test["text"] = test["text"].fillna("")
y = test["hate"].values

# v2: TF-IDF words + characters
v2 = joblib.load("models/classifier_v2.joblib")
X2 = hstack([v2["word"].transform(test["text"]), v2["char"].transform(test["text"])]).tocsr()
p_v2 = v2["model"].predict_proba(X2)[:, 1]

# Transformer
PATH = "models/distilroberta_toxic"
tok = AutoTokenizer.from_pretrained(PATH)
clf = AutoModelForSequenceClassification.from_pretrained(PATH).to("cuda").eval()
texts = test["text"].tolist()
probs = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for i in range(0, len(texts), 128):
        enc = tok(texts[i:i + 128], truncation=True, max_length=128,
                  padding=True, return_tensors="pt").to("cuda")
        probs.extend(torch.softmax(clf(**enc).logits.float(), dim=1)[:, 1].cpu().numpy())
p_tr = np.array(probs)

pd.DataFrame({"text": test["text"], "hate": y, "p_v2": p_v2, "p_transformer": p_tr}).to_csv(
    "data/processed/hate_test_scores.csv", index=False)


def summarize(name, p, cut, low, high):
    pred = (p > cut).astype(int)
    allow, review = p < low, p > high
    llm = ~allow & ~review
    misses = int((allow & (y == 1)).sum())
    flags = int((review & (y == 0)).sum())
    print(f"{name}: F1={f1_score(y, pred):.3f} precision={precision_score(y, pred):.3f} "
          f"recall={recall_score(y, pred):.3f} | routing: misses={misses} flags={flags} "
          f"LLM={llm.mean()*100:.1f}% human={review.mean()*100:.1f}%")


# v2 uses its own routing (0.02 / 0.90) and cutoff (0.10); transformer uses (0.02 / 0.95) and cutoff (0.11)
summarize("v2", p_v2, 0.10, 0.02, 0.90)
summarize("transformer", p_tr, 0.11, 0.02, 0.95)