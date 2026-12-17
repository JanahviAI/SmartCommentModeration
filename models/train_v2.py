import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

train = pd.read_csv("data/processed/jigsaw_train.csv")
text = train["comment_text"].fillna("")

word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                       max_features=150000, sublinear_tf=True)
X = hstack([word.fit_transform(text), char.fit_transform(text)]).tocsr()

model = CalibratedClassifierCV(LogisticRegression(max_iter=2000, C=4), method="isotonic", cv=5)
model.fit(X, train["toxic"])

joblib.dump({"word": word, "char": char, "model": model}, "models/classifier_v2.joblib")
print("Saved models/classifier_v2.joblib")