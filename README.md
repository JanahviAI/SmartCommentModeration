# SmartCommentModeration

A hybrid comment moderation pipeline. Cheap rules and a fine-tuned classifier handle most comments, and an LLM reviews only the uncertain ones. Anything that could lead to an account penalty goes to a human.

## How it works

1. **Rules:** high-precision patterns, such as email addresses and ALL-CAPS shouting. Matches go to human review.
2. **Classifier:** a fine-tuned DistilRoBERTa model, trained on the Jigsaw dataset for one epoch on a GPU, with calibrated probabilities.
   - Below 0.02: allowed automatically
   - Above 0.95: sent to a human
   - In between: sent to the LLM
3. **LLM reviewer:** Claude Haiku, returning a label, confidence, and reason as JSON.
   - The LLM may allow a comment only if it says not toxic with confidence of 0.90 or higher.
   - Anything else, including toxic verdicts and uncertain verdicts, goes to a human.

The LLM can clear a comment but never penalize one. Penalty-relevant decisions always go to a person.

Earlier classifiers (TF-IDF with word n-grams, and with word plus character n-grams) are kept in the repo for comparison.

## Results

## Results

Each classifier uses its adopted routing thresholds. The LLM rule is the 0.90 confidence rule. Each model's test split result was measured once, after its choices were fixed on validation.

**Table 1: Jigsaw test split (23,936 comments, 2,294 toxic)**

| Model | Toxic published by mistake | Clean sent to humans | Sent to LLM | Auto-allowed | Classifier F1 | Classifier recall |
|---|---|---|---|---|---|---|
| v1: TF-IDF, words | 65 | 112 | 25.6% | 68.4% | 0.765 | 0.690 |
| v2: TF-IDF, words + characters | 46 | 15 | 22.7% | 72.7% | 0.700 | 0.932 |
| Transformer, 1 epoch (adopted) | **33** | 20 | **16.8%** | **78.4%** | 0.734 | 0.954 |
| Transformer, 2 epochs | not run on test | not run on test | n/a | n/a | n/a | n/a |

The 2-epoch model was compared on validation only. It was slightly cheaper at 5:1, 10:1, and 20:1 (0.3% to 2.2%), which did not justify double the training time.

**Table 2: Measuring Hate Speech test split (5,935 comments, 1,553 hateful). Transfer test: Jigsaw thresholds, not retuned.**

| Model | Hateful published by mistake | Share sent to humans | Sent to LLM | Classifier F1 |
|---|---|---|---|---|
| v1: TF-IDF, words | 43 (2.8%) | 33.0% | 54.6% | 0.550 |
| v2: TF-IDF, words + characters | 32 (2.1%) | 28.9% | 54.7% | 0.523 |
| Transformer, 1 epoch | 20 (1.3%) | 33.5% | 47.3% | 0.521 |
| Transformer, 2 epochs | not run | not run | n/a | n/a |

v1 used routing thresholds 0.02 / 0.70. v2 used 0.02 / 0.90 and the transformer used 0.02 / 0.95. The F1 scores are close to a tie for v2 and the transformer. The transformer publishes fewer hateful comments, but sends more clean comments to humans.

**Table 3: Identity bias (Measuring Hate Speech test, non-hateful comments, matched to 30% overall false alarm rate)**

| Model | Gender | Origin | Spread (max minus min) |
|---|---|---|---|
| v1: TF-IDF, words | not run at matched rate (single cutoff: overall 29.5%, gender 40.4%, origin 14.5%) | | |
| v2: TF-IDF, words + characters | 42.3% | 14.1% | 0.282 |
| Transformer, 1 epoch | 42.1% | 13.7% | 0.284 |

Both models show the same group gap, so the cause is in the training data and labels, not the architecture.

**Table 4: LLM stage (uncertain band only, 150 test-split comments, 47 toxic, v2 prompt, Claude Haiku 4.5, 0.90 rule)**

| Measure | Result |
|---|---|
| Toxic comments allowed by the LLM | 5 of 47 (10.6%) |
| Clean comments sent to humans | 52 of 103 (50.5%) |

This is the weakest part of the system. It is measured on a single sample and was not run on the full uncertain band. A stronger model or a second sample would need its own test run.

**Not measured:** the LLM stage for v1 and v2 separately, the 2-epoch model on Measuring Hate Speech, and an identity audit for the 2-epoch model.

The transformer was selected on validation, not on the test split. It has the fewest toxic comments published by mistake and sends the least to the LLM. Its classifier F1 is slightly below v1's because its cutoff (0.11) was chosen for recall under a cost rule that penalizes a missed toxic comment 10 times more than a false alarm.

**Identity audit (Measuring Hate Speech test split, non-hateful comments, TF-IDF classifier):**
- Overall false positive rate: 29.5%
- Gender 40.4%, sexuality 38.8%, disability 40.9% (small sample), age 30.8% (small sample)
- Race 22.9%, religion 18.0%, origin 14.5%, politics 22.0%

This audit was run on the TF-IDF classifier. It has not yet been repeated for the transformer.

**Cross-dataset transfer (Measuring Hate Speech test split, thresholds from Jigsaw validation, not retuned):**
- v2: F1 0.523, hateful missed 32, clean sent to humans 833, LLM 54.7%, human 28.9%.
- Transformer: F1 0.521, hateful missed 20, clean sent to humans 970, LLM 47.3%, human 33.5%.
- F1 is a tie. The transformer misses fewer hateful comments but sends more clean comments to humans.

**Identity bias, matched to 30% overall false positive rate (Measuring Hate Speech test, non-hateful comments):**
- Gender 42% for both models; origin 14% for both. Spread 0.28 for both.
- Neither model reduces the gap between groups. The bias comes from the data and labels, not the architecture.
- The per-group comparison for disability uses 115 comments and is not reliable.

**Epochs (Jigsaw validation, cost ratios 5:1, 10:1, 20:1):**
- The 2-epoch model is cheaper at all three ratios, by 0.3% to 2.2%. The gain is small and changes the error mix by policy.
- Adopted model remains the 1-epoch transformer.


**Small-sample comparison (100 comments, 11 toxic, TF-IDF classifier vs. hybrid):** the classifier alone had no false positives and 5 misses. The hybrid had 5 false positives and 3 misses, using 23 LLM calls.

**LLM stage, test split (150 comments from the uncertain band, 47 toxic, v2 prompt, 0.90 rule):** The LLM allowed 5 of 47 toxic comments (about 11%) and sent 52 of 103 clean comments to humans (about 50%). This is the most representative measurement of the LLM stage, and it shows the LLM is the weakest part of the system. An earlier 100-comment check on validation data, which had fewer toxic cases, is not directly comparable.

## Limitations

- **The LLM trade-off is not solved.** The 0.90 rule reduces toxic comments allowed but increases human review. Reducing both LLM calls and human reviews would require a more accurate LLM or a narrower uncertain band, neither of which is measured here.
- **LLM sample size.** The LLM was measured on 150 test-split comments from the uncertain band. That's a single sample, and a larger run would narrow the estimate. The LLM was not run on the full uncertain band, which was too costly for this project.
- **Epoch comparison is small and validation-only.** The 2-epoch model was not evaluated on Measuring Hate Speech, and the gain on Jigsaw is small.
- **Residual misses at the LLM threshold.** Of the 3 toxic-labeled comments still allowed at 0.90, one appears to be a label error (a fictional reference), and two are borderline (a meta discussion quoting an abusive phrase, and mild name-calling about a past edit). None is a clear case of targeted abuse. This is reported as a limit of the label definition, not as a confirmed model failure.
- **Label definitions differ.** Jigsaw's `toxic` label includes profanity that isn't aimed at anyone. The LLM prompt counts only insults, threats, or abuse toward a person or group. Some apparent misses are label disagreements.
- **Single-epoch training.** The transformer was trained for one epoch. More training was not tested.
- **Small samples.** The three-way comparison uses 11 toxic comments, so differences of one or two comments are noise.
- **Age of data.** Jigsaw is from 2017–2018 and Measuring Hate Speech from 2020. Neither reflects current platform language.
- **Cross-dataset drop.** The Jigsaw-trained TF-IDF classifier scored F1 0.55 on Measuring Hate Speech. This is a generalization limit, not a bug. The transformer was not tested on that dataset.
- **English only.**

## Setup

1. Create and activate a virtual environment:

   ```powershell
   python -m venv commentenv
   .\commentenv\Scripts\Activate.ps1
   ```

2. Install the project requirements:

   ```powershell
   pip install -r requirements.txt
   ```

3. Install PyTorch with CUDA support (this command matches a CUDA 12.8 driver; for other setups, get the command from pytorch.org):

   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

4. Add your Anthropic key to a `.env` file in the project root:

   ```
   ANTHROPIC_API_KEY=your-key-here
   ```

5. Download the Jigsaw Toxic Comment Classification dataset from its Kaggle competition page, extract `train.csv`, and place it in `data/raw/jigsaw/`.

For the exact package versions used in the results, see `requirements-lock.txt`.

## Running the pipeline

**Core pipeline (TF-IDF baseline and routing):** run these from the project root, in order:
1. `python -m scripts.make_jigsaw_splits`
2. `python -m scripts.make_hate_splits`
3. `python -m scripts.train_baseline`
4. `python -m scripts.calibrate`
5. `python -m scripts.sweep_thresholds`
6. `python -m scripts.final_test`

**Transformer pipeline (adopted model):** requires a CUDA GPU, and training takes a while. Run these after the core pipeline:
1. `python -m models.train_transformer`
2. `python -m scripts.eval_transformer`
3. `python -m scripts.sweep_transformer_routing`
4. `python -m scripts.final_transformer`

The LLM is off by default. Set `LLM_MAX_CALLS` to a positive number to enable it for a run, for example `$env:LLM_MAX_CALLS="20"` in PowerShell. Each run is capped at that number of API calls.

## Decisions

Every design choice, its evidence, and the date it was made are recorded in `reports/decisions.md`.