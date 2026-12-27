# Arabic and Classical Chinese specialists

This directory covers the ten language and fold committees and their shared decision model. It uses the development partition only. The first-stage classifier and neural adapters must already have supplied their out-of-fold scores.

## Running the code

Use the CPU environment from the repository root. The first command checks the feature and decision contracts on synthetic passages. The second command writes eleven fitted files to a new directory.

```powershell
python -I -B training_specialists/smoke.py
python -I -B training_specialists/train_specialists.py data/2_train.json work private/specialists
```

Required inputs are the unmodified official training file, the repository's `development.mask` and `development.csv`, and the following files in `work`.

* `v23.npz` from `training_first/refit.py` contains the five state fields for each of the 21,600 development passages in both the original and reflowed view. The keys are `raw` and `cal`. Each row must come from a model trained without that source.
* Twenty archives from `training_adapter` supply held-fold margins for five folds, two backbones and two input forms. Use names such as `general4_fold50.npz` and `word14_fold54.npz`. The loader checks `train` and `ix` against the plan before using `score`. The matrix columns are general 4B, general 14B, Arabic 4B and Arabic 14B. The last two columns are zero outside Arabic.

## Model construction

1. `prepare` constructs the normalized and alphabetic views from each passage. Arabic retains single spaces between words. The Chinese view joins consecutive spans. Random layout variants are generated in fixed order with separate seeds for normalized text and Chinese sentence breaks.
2. `fit_pair` and `trainpair` exclude a complete source fold. The normalized specialist combines character likelihoods, surface statistics and boundary features. Its count tables use another held fold for training scores. A logistic classifier reads likelihoods alone. A separate layout model distinguishes original lines from synthetic reflows.
3. For alphabetic content, both languages have a linear SVM on hashed character sequences of lengths one through three. Chinese also has a boosted classifier and a second layout detector. The lexical columns use the same digest conversion as the public inference code.
4. `fit_committees` writes one paired model per language and held fold. `fit_decision` uses the corresponding held-out scores. The first approval model learns when the normalized specialist can overturn the initial label. Each document has a total weight of one across its qualifying views. The Chinese body model uses two margins. The Arabic confirmation model uses seven, including the two word-preserving neural scores. Within each held fold it uses another four-way source split to form reference distributions for the two challenge directions.

`decision.joblib` contains the approval classifier, the two confirmation models and the Arabic reference arrays. `review.py` applies the frozen rules. This extraction covers the training path that produced the restricted committees, through revision 34. It does not fit later permission models, the Arabic cadence extension or the final residual readouts. Earlier experiments and their validation loops are excluded. The [source manifest](source_hashes.json) identifies the contributing modules before extraction. File management was replaced by explicit input and output arguments.

## Checks and limits

The synthetic check exercises both language paths, normalized and reflowed scores, body features and all 23 approval columns. It compares a batched prediction with the single-passage interface using the original relative and absolute tolerances of 1e-5 and 1e-7. Float32 linear scores can differ at the last decimal places. The check also exercises the decision fit with synthetic scores.

Matching dimensions alone cannot authenticate the provenance or document order of a regenerated state matrix. Exact agreement of a fresh full-data training run with the archived parameter files has not been established. Use the released parameters for inference. Keep experimental scores and newly trained files outside version control.
