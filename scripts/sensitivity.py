import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

train = pd.read_csv("data/processed/jigsaw_train.csv")
val = pd.read_csv("data/processed/jigsaw_val.csv")
tr_text = train["comment_text"].fillna("")
va_text = val["comment_text"].fillna("")
ytr, yva = train["toxic"].values, val["toxic"].values

word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                       max_features=150000, sublinear_tf=True)
Xtr = hstack([word.fit_transform(tr_text), char.fit_transform(tr_text)]).tocsr()
Xva = hstack([word.transform(va_text), char.transform(va_text)]).tocsr()

model = CalibratedClassifierCV(LogisticRegression(max_iter=2000, C=4), method="isotonic", cv=5)
model.fit(Xtr, ytr)
p = model.predict_proba(Xva)[:, 1]

for cost_miss in [5, 10, 20]:
    best = None
    for cut in np.arange(0.05, 0.95, 0.05):
        pred = (p > cut).astype(int)
        flags = int(((pred == 1) & (yva == 0)).sum())
        misses = int(((pred == 0) & (yva == 1)).sum())
        cost = cost_miss * misses + flags
        if best is None or cost < best[1]:
            best = (round(cut, 2), cost, misses, flags)
    print(f"miss cost {cost_miss}:L cutoff={best[0]} misses={best[2]} flags={best[3]}")