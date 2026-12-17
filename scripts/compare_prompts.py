import pandas as pd
import llm.reviewer as rv

NEW_RULE = (
    "\nProfanity or swearing alone, when it is not aimed at a person or group, "
    "is not toxic. Describing a file, product, or topic with a swear word is not toxic.\n"
)

sample = pd.read_csv("data/processed/prompt_sample.csv")
sample["text"] = sample["text"].fillna("")

OLD_PROMPT = rv.PROMPT
NEW_PROMPT = OLD_PROMPT.replace("Comment:", NEW_RULE + "Comment:", 1)


def run(prompt, version):
    rv.PROMPT = prompt
    rv.PROMPT_VERSION = version
    return [rv.review(t)["label"] for t in sample["text"]]


sample["old"] = run(OLD_PROMPT, "v1")
sample["new"] = run(NEW_PROMPT, "v2")


def counts(col):
    allowed_toxic = int(((sample[col] == "not_toxic") & (sample["truth"] == 1)).sum())
    flagged_clean = int(((sample[col] != "not_toxic") & (sample["truth"] == 0)).sum())
    return allowed_toxic, flagged_clean


print("old prompt: toxic allowed / clean flagged =", counts("old"))
print("new prompt: toxic allowed / clean flagged =", counts("new"))