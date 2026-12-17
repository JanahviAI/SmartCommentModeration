# SmartCommentModeration

A hybrid comment moderation pipeline. Cheap rules and a calibrated classifier handle most comments, and an LLM reviews only the uncertain ones. Anything that could lead to an account penalty goes to a human.

## How it works

1. **Rules:** high-precision patterns, such as email addresses and ALL-CAPS shouting. Matches go to human review.
2. **Classifier:** a fine-tuned DistilRoBERTa model, trained on the Jigsaw dataset for one epoch on a GPU.
   - Below 0.02: allowed automatically
   - Above 0.95: sent to a human
   - In between: sent to the LLM
3. **LLM reviewer:** Claude Haiku, returning a label, confidence, and reason as JSON.
   - The LLM may allow a comment only if it says not toxic with confidence of 0.90 or higher.
   - Anything else, including toxic verdicts and uncertain verdicts, goes to a human.

The LLM can clear a comment but never penalize one. Penalty-relevant decisions always go to a person.

Earlier classifiers (TF-IDF with word n-grams, and with character n-grams) are kept in the repo for comparison.

## Results

**Final test split (Jigsaw, 23,936 comments, reported once):**

| Measure | v1 (word n-grams) | v2 (word + character n-grams) |
|---|---|---|
| Routing: auto-allowed | 68.4% | 72.7% |
| Routing: sent to LLM | 25.6% | 22.7% |
| Routing: sent to human | 6.0% | 4.6% |
| Toxic comments published by mistake | 65 of 2,294 (2.8%) | 46 of 2,294 (2.0%) |
| Clean comments sent to humans | 112 | 15 |
| Classifier F1 (toxic, at cutoff 0.5 for v1, 0.10 for v2) | 0.765 | 0.700 |
| Classifier recall (toxic) | 0.690 | 0.932 |

v2 is the adopted model. Its classifier F1 is lower by design: its cutoff was chosen to catch more toxic comments, which is what the routing table reflects.

**Identity audit (Measuring Hate Speech test split, non-hateful comments):**
- Overall false positive rate: 29.5%
- Gender 40.4%, sexuality 38.8%, disability 40.9% (small sample), age 30.8% (small sample)
- Race 22.9%, religion 18.0%, origin 14.5%, politics 22.0%

**Small-sample comparison (100 comments, 11 toxic):** the v1 classifier alone had no false positives and 5 misses. The hybrid had 5 false positives and 3 misses, using 23 LLM calls. This comparison was run on v1 and is not repeated for v2.

## Limitations

- **The full hybrid was not evaluated at scale.** The LLM stage was tested on about 20 to 30 comments, so its share of the final error rate is not measured. Running it across the full test set was too costly for this project.
- **Label definitions differ.** Jigsaw's `toxic` label includes profanity that isn't aimed at anyone. The LLM prompt counts only insults, threats, or abuse toward a person or group. Some "misses" are label disagreements.
- **Small samples.** The three-way comparison uses 11 toxic comments, so differences of one or two comments are noise.
- **Age of data.** Jigsaw is from 2017–2018 and Measuring Hate Speech from 2020. Neither reflects current platform language.
- **Cross-dataset drop.** The Jigsaw-trained classifier scored F1 0.55 on Measuring Hate Speech, a generalization limit, not a bug.
- **English only.**
- **Residual misses at the LLM threshold.** On a 100-comment sample, the LLM stage with the 0.90 rule let through 3 toxic-labeled comments. Read by hand, one appears to be a label error, and two are borderline (a meta discussion quoting an abusive phrase, and mild name-calling about a past edit). None is a clear case of targeted abuse. This is reported as a limit of the label definition, not as a confirmed model failure.
- **LLM sample size.** The LLM stage was evaluated on 100 comments, so differences of a few comments are not statistically strong.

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