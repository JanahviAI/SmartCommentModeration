import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

train = pd.read_csv("data/processed/jigsaw_train.csv")
val = pd.read_csv("data/processed/jigsaw_val.csv")

vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=100000, sublinear_tf= True)
X_train = vec.fit_transform(train["comment_text"].fillna(""))
X_val = vec.transform(val["comment_text"].fillna(""))

# No class_weight here: calibration corrects the probabilities, so we want the raw class frequencies
base=LogisticRegression(max_iter=1000)
model = CalibratedClassifierCV(base, method="isotonic", cv=5)
model.fit(X_train, train["toxic"])

probs=model.predict_proba(X_val)[:,1]
y = val["toxic"].values

print("Brier score (lower is better):", round(brier_score_loss(y, probs), 4))

# Compare predicted probability with the real tocix rate in each bin
frac_pos, mean_pred = calibration_curve(y, probs, n_bins=10, strategy="quantile")
for p, f in zip(mean_pred, frac_pos):
    print(f"predicted {p:.2f} actual {f:.2f}")

pd.DataFrame({"comment_text": val["comment_text"], "toxic": y, "p_toxic": probs}).to_csv(
    "data/processed/jigsaw_val_probs.csv", index=False
)