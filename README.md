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

**Final test split (Jigsaw, 23,936 comments). Each model was reported once.**

| Measure | v1 (TF-IDF, words) | v2 (TF-IDF, words + characters) | Transformer (adopted) |
|---|---|---|---|
| Toxic comments published by mistake | 65 of 2,294 (2.8%) | 46 of 2,294 (2.0%) | **33 of 2,294 (1.4%)** |
| Clean comments sent to humans | 112 | 15 | 20 |
| Sent to LLM | 25.6% | 22.7% | **16.8%** |
| Auto-allowed | 68.4% | 72.7% | **78.4%** |
| Sent to human | 6.0% | 4.6% | 4.9% |
| Classifier recall (toxic) | 0.690 | 0.932 | 0.954 |
| Classifier F1 (toxic) | 0.765 | 0.700 | 0.734 |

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