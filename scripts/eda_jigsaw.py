import pandas as pd

df=pd.read_csv("data/raw/jigsaw/train.csv")
labels=["toxic","severe_toxic", "obscene", "threat", "insult", "identity_hate"]

print("Total comments:", len(df))
print("\nShare of comments with each label:")
print(df[labels].mean().round(4))
print("\nComments with no label at all:", (df[labels].sum(axis=1)==0).mean().round(4))