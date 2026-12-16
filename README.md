# SmartCommentModeration

A hybrid comment moderation pipeline. Cheap rules and a calibrated classifier handle most comments, and an LLM reviews only the uncertain ones. Anything that could lead to an account penalty goes to a human.

## How it works

1. **Rules:** high-precision patterns, such as email addresses and ALL-CAPS shouting. Matches go to human review.
2. **Classifier:** TF-IDF features with calibrated logistic regression, trained on the Jigsaw dataset.
   - Below 0.02: allowed automatically
   - Above 0.70: sent to a human
   - In between: sent to the LLM
3. **LLM reviewer:** Claude Haiku, returning a label, confidence, and reason as JSON. It only decides when unsure of nothing; low-confidence or uncertain results go to a human.

## Results

**Final test split (Jigsaw, 23,936 comments, reported once):**

| Measure | Value |
|---|---|
| Classifier alone F1 (toxic) | 0.765 |
| Classifier precision / recall | 0.859 / 0.690 |
| Auto-allowed by classifier and rules | 68.4% |
| Sent to LLM | 25.6% |
| Sent to human | 6.0% |
| Toxic comments auto-allowed | 65 of 2,294 (2.8%) |

**Identity audit (Measuring Hate Speech test split, non-hateful comments):**
- Overall false positive rate: 29.5%
- Gender 40.4%, sexuality 38.8%, disability 40.9% (small sample), age 30.8% (small sample)
- Race 22.9%, religion 18.0%, origin 14.5%, politics 22.0%

**Small-sample comparison (100 comments, 11 toxic):** the classifier had no false positives and 5 misses. The hybrid had 5 false positives and 3 misses, using 23 LLM calls.

## Limitations

- **The full hybrid was not evaluated at scale.** The LLM stage was tested on about 20 to 30 comments, so its share of the final error rate is not measured. Running it across the full test set was too costly for this project.
- **Label definitions differ.** Jigsaw's `toxic` label includes profanity that isn't aimed at anyone. The LLM prompt counts only insults, threats, or abuse toward a person or group. Some "misses" are label disagreements.
- **Small samples.** The three-way comparison uses 11 toxic comments, so differences of one or two comments are noise.
- **Age of data.** Jigsaw is from 2017–2018 and Measuring Hate Speech from 2020. Neither reflects current platform language.
- **Cross-dataset drop.** The Jigsaw-trained classifier scored F1 0.55 on Measuring Hate Speech, a generalization limit, not a bug.
- **English only.**

## Setup

```bash
python -m venv commentenv
pip install -r requirements.txt
```

Add your Anthropic key to a `.env` file:

```
ANTHROPIC_API_KEY=your-key-here
```

Put the Jigsaw `train.csv` in `data/raw/jigsaw/`. Then run the scripts in order: `make_jigsaw_splits`, `make_hate_splits`, `train_baseline`, `calibrate`, `sweep_thresholds`, and `final_test`.

The LLM is off by default. Set `LLM_MAX_CALLS` to a positive number to enable it for a run.

## Decisions

Every design choice and its evidence is in `reports/decisions.md`.