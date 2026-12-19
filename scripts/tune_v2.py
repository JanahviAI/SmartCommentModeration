import pandas as pd
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import recall_score, precision_score

COST_MISS = 10   # toxic comment published by mistake
COST_FLAG = 1    # clean comment sent to a human

train = pd.read_csv("data/processed/jigsaw_train.csv")
val = pd.read_csv("data/processed/jigsaw_val.csv")
tr_text = train["comment_text"].fillna("")
va_text = val["comment_text"].fillna("")
ytr = train["toxic"].values
yva = val["toxic"].values

word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                       max_features=150000, sublinear_tf=True)

Xtr_w, Xva_w = word.fit_transform(tr_text), word.transform(va_text)
Xtr_c, Xva_c = char.fit_transform(tr_text), char.transform(va_text)

setups = {
    "word only": (Xtr_w, Xva_w),
    "word + char": (hstack([Xtr_w, Xtr_c]).tocsr(), hstack([Xva_w, Xva_c]).tocsr()),
}

for name, (Xt, Xv) in setups.items():
    model = CalibratedClassifierCV(LogisticRegression(max_iter=2000, C=4), method="isotonic", cv=5)
    model.fit(Xt, ytr)
    p = model.predict_proba(Xv)[:, 1]

    best = None
    for cut in np.arange(0.05, 0.95, 0.05):
        pred = (p > cut).astype(int)
        flags = int(((pred == 1) & (yva == 0)).sum())
        misses = int(((pred == 0) & (yva == 1)).sum())
        cost = COST_MISS * misses + COST_FLAG * flags
        if best is None or cost < best["cost"]:
            best = {"cut": round(cut, 2), "cost": cost, "misses": misses, "flags": flags,
                    "recall": round(recall_score(yva, pred), 3),
                    "precision": round(precision_score(yva, pred), 3)}
    print(name, best)