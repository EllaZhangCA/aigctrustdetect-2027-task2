# Initial classifier and directional calibration

These CPU functions reproduce the fitting logic behind `full23.joblib` and `policy.joblib`. Run from the repository root with the environment in `cpu.txt`. The source files import the public version of `passage.py`, including its digest lookup for vocabulary features.

## Development fits

```powershell
python -I -B training_first/smoke.py
python -I -B training_first/refit.py data/2_train.json work
python -I -B training_first/refit.py data/2_train.json work --policy
```

The smoke test generates artificial strings and scores. The second command fits five source-disjoint training subsets and saves `work/v23.npz`. It requires the official training file, `development.mask` and `development.csv`. The reader retains the first occurrence of each passage in the selected pairs, human before generated. It checks 21,600 passages from 3,597 related sources. Each held-out passage receives an original state and a state for a 53-character reflow. The latter preserves word boundaries outside Chinese. The state columns are the raw prediction, canonical prediction, reviewed prediction, layout class and line-risk flag.

Before the third command, place all twenty held-fold adapter score archives in the same work directory. Use the training outputs for both model sizes. Filenames follow `general4_fold50.npz` through `general4_fold54.npz`, with analogous names for 14B and the Arabic `word` view. Each file supplies `train`, `ix` and `score` in development order. The command checks the split indices and writes a new `policy.joblib`. Keep generated states, scores and weights in a private working directory.

## First-stage model

`fit_first.py` builds a character classifier and two class-conditional count models, using held-fold scores as inputs to language-specific trees. Each source receives one training augmentation. The model uses an original-to-augmented weight ratio of 3 to 1. The boundary classifier must obtain support from a feature-subspace tree to replace the canonical decision. A layout classifier and a separate inserted-line-break detector can block that replacement. See `passage.replay` for these checks.

The final deployment fit used 24,000 distinct passages and 3,994 related sources from all training pairs. The [full training assignment](../full_plan/) includes the 397 additional groups. The internal group numbers seed the augmentation. The historical run reused the earlier linear model and count tables and verified the earlier tree models against the new fit. The public fitting function recomputes these components. Use the frozen model for prediction. Never substitute its in-sample predictions for the held-fold states used to fit the policy.

## Directional policy

`fit_policy.py` sets separate strict rank thresholds by backbone, fold, language and proposed class. For each direction, it fits a standardized logistic model on cases where both general margins favor a challenge to the initial decision. Repeated views share a total weight of one per document. `policy.py` applies all rank checks, additional Arabic word evidence and direction-specific probabilities at inference. These functions precede the specialist logic in `review.py`.

[Numerical check](policy_check.json) compares a CPU refit from the archived development states and margins with the frozen policy. All 80 thresholds and both sets of scaler statistics, coefficients and intercepts matched exactly. This check does not establish equality of regenerated hidden states or first-stage scores.

[Source hashes](source_hashes.json) identify the original local research modules and contributing functions. The public extraction removes cache management, combines training utilities, uses explicit arguments for scores and folds, and converts selected lexical features to the public lookup format. Hashes identify the original modules before extraction and formatting. No original training passages, source identifiers, model scores or document-level outputs are included here.
