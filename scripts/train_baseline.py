import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

train = pd.read_csv("data/processed/jigsaw_train.csv")
val = pd.read_csv("data/processed/jigsaw_val.csv")

vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=100000, sublinear_tf=True)
X_train=vec.fit_transform(train["comment_text"].fillna(""))
X_val=vec.transform(val["comment_text"].fillna(""))

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train, train["toxic"])

pred=model.predict(X_val)
print(classification_report(val["toxic"], pred, digits=3))
print("Toxic F1:", round(f1_score(val["toxic"], pred), 3))
