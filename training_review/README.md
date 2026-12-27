# Fitting the final StateReview readouts

This directory implements the deployment fit for the last review stage. Run it from the repository root in the CPU environment from `cpu.txt`. It consumes training-side features and out-of-fold predictions. No evaluation passages or service calls are needed.

## Inputs

1. `development.csv` lists 21,600 distinct development texts in their fixed feature order. It contains integer columns `group`, `fold`, `lang` and `y`. The 3,597 related-source groups stay intact across folds 0–4. Scripts 0–3 denote Greek, Arabic, Chinese and Latin. Labels 0 and 1 denote human and generated text. The program also accepts an NPZ with the same four vectors.
2. Prepare `v23.npz` in the directory passed to `--margins`. Its `raw` array has shape (21600, 5). Column 2 is the out-of-fold first-stage decision for the original passage. For each fold, fit the first stage on the other four folds, run its five-field replay on the held-out rows and restore the original row order. Use the corresponding fold model for each row. The full-data first-stage fit and the gold labels are unsuitable substitutes.
3. Supply the two adapter training directories in 4B, 14B order. Each contains `general/featuresK.npy` and `word/featuresK.npy`, where K is 4 or 14. These are uint16 BF16 bit patterns from the frozen backbone just before the last feed-forward block. Shapes are (21600, 12, width) and (5400, 12, width), with width 2560 or 5120. The word view uses the Arabic subset in original order.
4. Each adapter directory also supplies ten files named `generalK_fold5F.npz` or `wordK_fold5F.npz` for F from 0 to 4. Each file contains sorted, zero-based global development indices `train` and `ix`, and a one-dimensional held-out margin vector `score` aligned with `ix`. The word files cover only Arabic. Positive margins favor generated text.

For a pooled margin directory, replace `--adapters train4 train14` with `--general general --word word` and place all 20 score files with `v23.npz`. If the word arrays include alternative layouts, supply `--mapping maps.npz`. Its `idx` lists the Arabic global development indices and `raw` selects the corresponding original rows in the word arrays.

## Commands

The first command runs four small synthetic tests without weights. The second checks the development metadata, feature array headers and fold-specific score indices. The third fits the readouts and writes to a new directory.

```powershell
python -I -B training_review/test_train_review.py -v
python -I -B training_review/train_review.py --metadata development.csv --adapters train4 train14 --margins margins --check-only
python -I -B training_review/train_review.py --metadata development.csv --adapters train4 train14 --margins margins --output fitted_review
```

The four output files `research_0.npz` through `research_3.npz` follow the layout consumed by `action.py`. Compare parameters and predictions separately before replacing any files in a reproduction environment. The input checks cannot infer whether externally supplied first-stage decisions actually came from held-out models. Retain their training records.

## Estimation

The two feature blocks summarize the same twelve normalized positions. One records the mean direction and final position. The other records the difference between halves, mean absolute adjacent change and standard deviation. Channels are ordered general 4B, general 14B, then word 4B and word 14B for Arabic.

For each script and block, sum the channel Gram matrices in double precision. Each of five ridge fits excludes one source fold. Targets are −1 and +1. Human examples have weight 3 and generated examples 0.6. The penalty is half the mean squared radius about the training centroid. The intercept is unpenalized. Convert each dual solution to a linear weight vector and check its held-out predictions within 1e−8.

Fit one standardized logistic regression per script with C = 0.25 on the first-stage decision, adapter margins and both held-out ridge scores. Absorb the standardization into the coefficients and intercept and verify probabilities within 1e−10. At inference the five probabilities are averaged. Changes are subject to the existing direction and confidence rules.

This is a refit for deployment. Evaluating the fitted logistic classifier on these same development labels would overstate generalization. The separate development comparisons excluded the outer evaluation fold from all inner fits. The synthetic tests check compilation, held-label isolation for ridge, source separation and input handling. They do not establish numerical equivalence of a full training run.

[Source fingerprints](source_hashes.json) identify the original research files by SHA-256. This extraction separates the training functions from the original cache layout, evaluation harness and GPU replay checks.
