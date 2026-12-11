import joblib 
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

train = pd.read_csv("data/processed/jigsaw_train.csv")
text= train["comment_text"].fillna("")

vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=100000, sublinear_tf=True)
X = vec.fit_transform(text)

model=CalibratedClassifierCV(LogisticRegression(max_iter=1000), method="isotonic", cv=5)
model.fit(X, train["toxic"])

joblib.dump({"vectoriser": vec, "model": model}, "models/classifier.joblib")
print("Saved models/classifier.joblib")