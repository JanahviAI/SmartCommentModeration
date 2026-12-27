# Decisions Log

## 1. Project scope
- Task: detect harmful comments in a moderation pipeline that handles about 10,000 comments per day.
- Architecture: hybrid. Rules handle clear cases, a calibrated TF-IDF + logistic regression classifier handles most comments, and Claude Haiku reviews only ambiguous comments.
- Human review: any outcome that could lead to an account penalty goes to a human. No automated penalties.
- Baselines for comparison: (a) classifier only, (b) LLM on every comment, (c) hybrid.

## 2. Datasets
- **Jigsaw Toxic Comment Classification (Kaggle):** Wikipedia talk page comments, 159,571 rows, six binary labels. Used for training and validation. Source: Kaggle competition download, `train.csv`.
- **Measuring Hate Speech (Hugging Face, ucberkeley-dlab):** Reddit, Twitter, and YouTube comments, 135,556 annotation rows for 39,565 unique comments. Used for the stress test and identity audit.
- **Civil Comments:** Considered and dropped. Reason: adds TensorFlow dependency and overlaps with Measuring Hate Speech's identity labels.

## 3. Label definitions
- **Jigsaw primary label:** `toxic` (binary, as provided).
- **Jigsaw secondary labels:** `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`. Reported separately because of small sample sizes.
- **Measuring Hate Speech label:** `hate = hate_speech_score > 0.5`. Threshold confirmed from the dataset card.
- **Ambiguous band:** `hate_speech_score` between -1 and 0.5 per the dataset card. Used for slice-level evaluation.
- **Counter/supportive speech:** `hate_speech_score` below -1. Treated as not hateful.

## 4. Aggregation
- Measuring Hate Speech has multiple annotator rows per comment. Aggregated to one row per `comment_id` using the mean score.
- Verified that `hate_speech_score` is identical across annotators for each comment (std = 0 for all comments with 2+ rows). Aggregation therefore has no effect on the result.
- Identity-related definition: a comment counts as identity-targeted if any annotator flagged any `target_*` group. This measures what the comment is about, not whether it contains an identity word.

## 5. Splits
- Jigsaw: duplicates removed on `comment_text`. Split 70/15/15 with `random_state=42`, stratified on `toxic`.
  - Train 111,699 / Validation 23,936 / Test 23,936. Toxic rate 9.58% in each.
- Measuring Hate Speech: aggregated first, then split 70/15/15 with `random_state=42`, stratified on the hate label.
  - Train 27,695 / Validation 5,935 / Test 5,935. Hate rate 26.17% in each.
- Splits are saved to `data/processed/` and are fixed. Never regenerate them mid-experiment.

## 6. Evaluation design
- **Main evaluation:** Jigsaw test split, primary metric F1 and recall on the toxic class. Accuracy reported only as a secondary figure, since 90% of comments are not toxic.
- **Stress test:** Train on Jigsaw, test on Measuring Hate Speech test split. Expected to drop because the datasets differ in source and label definition. Reported as a generalization result, not as a failure.
- **Identity audit:** Run on Measuring Hate Speech using the `target_*` columns. Metrics: false positive and false negative rates per group, counterfactual swap test, and manual review of 50 to 100 identity-term false positives.

## 7. Known limitations (to report)
- Both datasets are English only.
- Jigsaw is from 2017–2018 and Wikipedia talk pages. Measuring Hate Speech is from 2020 and Reddit, Twitter, and YouTube. Neither reflects current platform language.
- Rare labels (`threat` 0.3%, `identity_hate` 0.9%, `severe_toxic` 1.0%) have too few examples for reliable scores.
- Labels come from crowd annotators and can disagree.

## 8. Open decisions
- Final thresholds for routing (low and high confidence bands): to be chosen on the Jigsaw validation split only.
- LLM prompt and cost assumptions: to be set in Phase 3.
- Whether to use the card's `binary` config for Measuring Hate Speech: not needed, since the score-based label already matches the card's recommended cutoff.

## 9. Baseline results (Jigsaw validation)
- Model: TF-IDF (1–2 grams, min_df=2, max 100k features, sublinear TF) + logistic regression, class_weight=balanced
- Toxic: precision 0.642, recall 0.856, F1 0.733
- Accuracy: 0.940 (secondary)
- Evaluated on validation split only. Test split reserved for final reporting.

## 10. Routing thresholds (chosen on Jigsaw validation)
- Auto-allow if p_toxic < 0.02
- Send to human review if p_toxic > 0.70
- Send to LLM otherwise
- Validation result: 26.1% to LLM, 2.96% of toxic comments missed, 96 clean comments flagged to humans
- Rationale: missed toxic comments are the most costly error, so low threshold is set conservatively. Full sweep table in scripts output.

## 11. Rules layer (validated on Jigsaw validation)
- all_caps_shout: 93 hits, 71.0% toxic. Kept as review trigger.
- doxxing_email: 56 hits, 3.6% toxic. Kept for privacy review only; not evaluated as a toxicity signal.
- doxxing_phone: 9 hits, 22.2% toxic. Too few hits to judge; kept for privacy review.
- spam_link: 0 hits on this dataset. Untested; not claimed as a result.
- All rules route to human review, never to automatic action.

## 12. Router validation (Jigsaw validation split)
- ALLOW 67.9%, LLM 25.9%, REVIEW 6.2%
- Toxic missed by automatic allow: 67 of 2,294 (2.9%)
- Clean comments sent to review: 182 (includes rules-layer flags)
- LLM stage not yet implemented; LLM-routed comments are undecided in these numbers

## 13. Label definition mismatch (LLM sample, 20 comments)
- Jigsaw `toxic` includes profanity even when not directed at a person.
- LLM prompt defines toxic as insult, hate, threat, or abuse toward a person or group.
- The two "missed" toxic comments in the 20-comment sample were checked by hand:
  - 07a72f0b59459a3f: self-description, no attack. Label looks wrong.
  - a2b59513820e5d50: "The SVG is fucked up." Profanity about a file, not a person. Label is debatable.
- Decision: keep the moderation-focused definition. Report the mismatch as a limitation, not as a model failure.
- Sample is 20 comments, so no miss rate is claimed from it.

## 14. Stress test: Jigsaw-trained classifier on Measuring Hate Speech test split (n=5,935)
- Classifier alone (cutoff 0.5): F1 0.55, precision 0.456, recall 0.695
- Routing (0.02 / 0.70): auto-allowed 12.4%, LLM 54.6%, human 33.0%
- Hateful comments auto-allowed: 43 of 1,553 (2.8%)
- Interpretation: F1 drops across datasets because source and label definitions differ. Reported as a generalization limit.
- Cost note: LLM share is 54.6% here versus 25.9% on Jigsaw. Full LLM evaluation on this dataset is not affordable, so the comparison uses a capped sample.

## 15. Identity audit (Measuring Hate Speech test, non-hateful comments)
- Overall FPR: 29.5% (n=4,382)
- Gender 40.4% (n=1,790), sexuality 38.8% (n=968), disability 40.9% (n=115), age 30.8% (n=172)
- Race 22.9% (n=1,640), religion 18.0% (n=878), origin 14.5% (n=1,073), politics 22.0% (n=404)
- Every comment in this split targets at least one group, so no clean non-identity baseline exists here. Comparison uses the overall rate.
- Groups overlap; small-sample groups (disability, age) are reported with caution.

## 16. Three-way comparison (Jigsaw validation, 100-comment sample, seed 7)
- Sample has 11 toxic comments, so differences of 1–2 comments are noise.
- Classifier only: F1 0.706, FP 0, FN 5, 0 LLM calls
- Hybrid: F1 0.667, FP 5, FN 3, 23 fresh LLM calls (about 23% of sample)
- LLM only: F1 0.209, FP 66, FN 2, 7 fresh calls (run on cached comments only, so not a full cost measure)
- The LLM-only score is driven by the prompt counting "uncertain" as flagged. It shows how this prompt behaves, not the ceiling for LLMs.
- Cost: LLM calls are capped by LLM_MAX_CALLS. Measured spend is in the balance check, recorded separately.
- Full-validation runs were skipped for budget reasons. Results here are a small-sample estimate.

## 17. Final result (Jigsaw test split, reported once)
- Classifier alone (calibrated, cutoff 0.5): F1 0.765, precision 0.859, recall 0.690
- Routing (0.02 / 0.70): auto-allowed 68.4%, sent to LLM 25.6%, sent to human 6.0%
- Toxic comments auto-allowed by classifier and rules: 65 of 2,294 (2.8%)
- LLM-routed comments were not evaluated at full scale for budget reasons. Their decisions are not included in the numbers above.
- Classifier-alone numbers use a different setup from the baseline (balanced weights); they are not directly comparable.
- Test split used once. No further tuning after this point.

## 18. Cost-based cutoff (v2, validation only)
- Features: word 1–2 grams + character 3–5 grams (char_wb)
- Cost ratio: 10 units per missed toxic comment, 1 unit per false flag. Chosen as a policy assumption about harm versus moderator capacity; not optimized for F1.
- Sensitivity (validation): 5:1 → cutoff 0.15 (203 misses, 1,258 flags); 10:1 → 0.10 (151, 1,743); 20:1 → 0.05 (88, 2,714)
- Cutoff is sensitive to the ratio. The chosen ratio is a stated assumption and must be reviewed by whoever owns moderation policy.
- Test split not used for this choice.

## 19. v2 model selection (validation only)
- v2 = word 1–2 grams + character 3–5 grams, logistic regression, isotonic calibration. v1 kept for comparison.
- At every cost ratio tested (5:1, 10:1, 20:1), v2 has fewer misses and fewer flags than v1 at each model's best cutoff.
- Adopted v2 at cutoff 0.10 (10:1 policy assumption from section 18).
- v1 cutoffs at low thresholds flag heavily; v1 routing numbers from section 12 used a cutoff that is not the cost-optimal one, so they are superseded by v2.
- All selection on validation. Test split not yet used for v2.

## 20. v2 routing thresholds (validation only)
- Chosen: ALLOW below 0.02, REVIEW above 0.90, LLM in between.
- Validation at this setting: 44 toxic comments published (vs 67 for v1 routing), 16 clean comments sent to humans, 23.2% sent to LLM.
- Chosen by the 10:1 cost rule from section 18. Lowest total cost in the sweep.
- Thresholds were not tuned on the test split.
- Supersedes the v1 routing thresholds in section 10 for the router.

## 21. Final test-split result (reported once)
- v1 routing (0.02 / 0.70): auto-allowed 68.4%, LLM 25.6%, human 6.0%, toxic published 65 of 2,294, clean flagged 112
- v2 routing (0.02 / 0.90): auto-allowed 72.7%, LLM 22.7%, human 4.6%, toxic published 46 of 2,294, clean flagged 15
- v2 classifier at 0.10 cutoff: F1 0.70, precision 0.56, recall 0.932 (lower F1 by design; recall-focused cost policy)
- v2 was selected on validation (section 19–20). This is the single test-split evaluation of v2.
- LLM-routed comments are not evaluated at scale for budget reasons.
- The README's results table should be updated to v2, with v1 shown for comparison.

## 22. Fine-tuned transformer (validation only)
- Model: DistilRoBERTa, fine-tuned 1 epoch on Jigsaw train (111,699 comments), fp16, lr 2e-5, batch 32, max length 128.
- Validation at 10:1 rule: cost 2,484 (cutoff 0.11), misses 107, flags 1,414.
- v2 at 10:1 rule: cost 3,208 (cutoff 0.09), misses 133, flags 1,878.
- Transformer selected on validation. Only one epoch was run; more epochs were not tested.
- Test split not yet used for the transformer.

## 23. Transformer routing thresholds (validation only)
- Chosen: ALLOW below 0.02, REVIEW above 0.95, LLM in between.
- Validation: 33 toxic published, 21 clean flagged, 16.7% sent to LLM, cost 351 at 10:1.
- Chosen by the 10:1 cost rule from section 18. 0.95 is the top of the swept range, so a higher ceiling was not tested.
- Test split not used for this choice.

## 24. Final test-split result, transformer (reported once)
- Model: DistilRoBERTa fine-tuned 1 epoch, chosen on validation over v1 and v2 (sections 19 and 22).
- Classifier alone (cutoff 0.11): F1 0.734, precision 0.597, recall 0.954.
- Routing (0.02 / 0.95): auto-allowed 78.4%, LLM 16.8%, human 4.9%. Toxic published 33 of 2,294. Clean flagged 20.
- v1 and v2 results are in sections 17 and 21 for comparison.
- LLM-routed comments are still not evaluated at scale for budget reasons.
- This is the single test-split evaluation of the transformer. No further tuning on the test split.

## 25. Prompt change (20-comment validation sample)
- Old prompt: toxic allowed 1, clean flagged 6.
- New prompt (adds: swearing alone, not aimed at a person or group, is not toxic): toxic allowed 1, clean flagged 5.
- Difference of one comment on 20 is not conclusive. New prompt kept as a candidate for the final test on a separate sample.

## 26. LLM ALLOW confidence threshold (100-comment sample, v2 prompt)
- Without a threshold: 65 allowed, 6 toxic allowed, 0 to humans.
- Threshold 0.90: 41 allowed, 3 toxic allowed, 24 to humans.
- Threshold 0.95: 32 allowed, 3 toxic allowed, 33 to humans.
- Chosen: LLM may ALLOW only at confidence >= 0.90; anything less goes to a human.
- Sample is 100 comments, so differences of a few comments are not statistically strong.
- Residual misses at 0.90 (3 of 100 sample): the three remaining toxic-labeled comments were read by hand. One appears to be a label error (fictional reference). Two are borderline: a meta discussion quoting an abusive phrase, and mild name-calling about a past edit. None is a clear case of targeted abuse.
- Reported as a limit of the definition, not as clear model failure.

## 27. Cross-dataset comparison, v2 and transformer (Measuring Hate Speech test, n=5,935)
- Thresholds from Jigsaw validation, unchanged (transfer test, no retuning).
- v2 (cutoff 0.10, routing 0.02/0.90): F1 0.523; hateful missed 32; clean to humans 833; LLM 54.7%; human 28.9%.
- Transformer (cutoff 0.11, routing 0.02/0.95): F1 0.521; hateful missed 20; clean to humans 970; LLM 47.3%; human 33.5%.
- F1 is a tie. Transformer misses fewer hateful comments but sends more clean comments to humans.
- Not retuned on this dataset; a retuned comparison would be a separate, labeled experiment.

## 28. Identity bias, matched comparison (Measuring Hate Speech test, non-hateful comments)
- Matched to 30% overall false positive rate, so cutoffs differ but error rates are equal. v2 cutoff 0.61, transformer cutoff 0.81.
- Gender 42.3% (v2) and 42.1% (transformer); origin 14.1% and 13.7%.
- Spread: 0.282 (v2), 0.284 (transformer). Neither model is fairer by this measure.
- The transformer does not reduce the identity gap. The bias likely comes from training data and labels, not the architecture.
- Disability group n=115, so per-group differences of a few points are not reliable.

## 29. Two-epoch transformer (validation only)
- 1 epoch: cost 2,484 (10:1), misses 107, flags 1,414, cutoff 0.11.
- 2 epochs: cost 2,430 (10:1), misses 127, flags 1,160, cutoff 0.11.
- The 2-epoch model misses 20 more toxic comments and flags 254 fewer clean ones. The net cost gain is 2% under the 10:1 rule, which doesn't clearly justify double the training time.
- Decision: 1-epoch model kept as the adopted transformer, pending a check at other cost ratios.
- Test split not used for this comparison.

## 30. 1-epoch vs 2-epoch across cost ratios (validation only)
- 5:1: 1 epoch cost 1,806 (misses 175, flags 931); 2 epoch cost 1,784 (misses 199, flags 789).
- 10:1: 1 epoch cost 2,484 (misses 107, flags 1,414); 2 epoch cost 2,430 (misses 127, flags 1,160).
- 20:1: 1 epoch cost 3,269 (misses 68, flags 1,909); 2 epoch cost 3,258 (misses 55, flags 2,158). 2-epoch best cutoff is 0.02, the lowest value searched, so the true optimum may be lower.
- The 2-epoch model is cheaper at all three ratios, by 0.3% to 2.2%. The gain is small and changes the error mix by policy ratio.
- Decision: 1-epoch model kept as adopted transformer. 2-epoch reported as a tested variant.
- Test split not used for this comparison.

## 31. LLM stage on test split (150 comments, 47 toxic, v2 prompt, 0.90 rule)
- Toxic comments allowed by LLM: 5 of 47 (10.6%).
- Clean comments sent to humans: 52 of 103 (50.5%).
- This is the first LLM measurement on the test split. Earlier LLM results (section 26) were on 100 validation comments with fewer toxic cases, and are not directly comparable.
- The LLM stage is the weakest part of the system. The routing gains in sections 19 to 21 come from the classifier, not the LLM.
- No further tuning on this test sample. Any prompt change needs validation and a labeled second test.

## 32. Estimated hybrid miss rate (extrapolated, not measured end to end)
- Classifier and rules: 33 toxic published of 2,294 (1.4%).
- LLM band: about 25.6% of comments, roughly 4,000 in the test split. LLM allowed 10.6% of its toxic comments in a 150-comment sample.
- Extrapolated LLM misses: roughly 135 toxic published from the band.
- Estimated combined: roughly 170 of 2,294 (about 7%). This is a scaled estimate from a 150-comment sample, not a measured end-to-end result.
- A full end-to-end run on the test split would measure this directly, but it needs about 4,000 API calls, which is not affordable on this budget.

## 33. Score-as-context prompt (20-comment validation screen)
- Sample: 20 validation comments from the uncertain band, 6 toxic.
- Current prompt: 0 toxic allowed, 6 clean to humans.
- Score-as-context prompt: 0 toxic allowed, 6 clean to humans.
- No difference detected. Too small to conclude either way; the sample contains few of the failure cases.
- Not adopted. A larger validation test would be needed to evaluate it properly.