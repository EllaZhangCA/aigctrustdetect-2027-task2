# Arabic word and cadence review

The V37 refit uses 5,400 Arabic training passages from 900 source components. It trains a word classifier, a cadence classifier and a layout detector on four folds at a time. Each of the five sets predicts the fold excluded from its fit. A weighted logistic reviewer combines those held-out margins with scores from the earlier committees.

## Inputs

Use the CPU packages in `cpu.txt`. From the repository root, provide the unmodified official training file and the two output directories from `training_adapter/refit.py`. The driver reads `development.mask`, `development.csv`, the five fitted `weights/committee1_*.joblib` files and their digests in `weights.json`. Load serialized objects only from a trusted release.

```powershell
python -I -B training_arabic/train_arabic.py data/2_train.json train4 train14 arabic_refit.joblib
```

The final path must be new. The output has the same structure as `deployment.joblib`. The script relies on the earlier fitted committee and the four neural margin channels. It cannot regenerate those upstream models or the full detector on its own. The input directories must contain out-of-fold score archives for each size, each of the general and word-preserving views and each fold. Each archive contains the training rows, held rows and scores in the common development order. The reader checks that the rows match the expected fold. The fitted release remains the reference for prediction.

## Fit and decision

The word and cadence models see whitespace-normalized content. The layout classifier compares the original breaks with a deterministic reflow of the same words into lines of 3 to 18 words. The seed is 374103 plus the zero-based index in the full development sequence. This index is used only to create training perturbations. The cadence features measure repeated endings and approximate spacing. They do not assign classical meters.

A positive new margin favors human writing. The nine main inputs are the two new margins followed by the sign-reversed earlier tree, linear, body, general 4B, general 14B, word 4B and word 14B margins. The two layout outputs are kept separate for gating. Within each source component the logistic fit gives total weight 1 to human passages and 5 to machine passages, divided among members of each class. Both standardization and fitting use these weights. The estimator uses C = 0.5. Only the main reviewer controls the released decision. The other logistic fits are ablations.

The extra review can reverse a machine label only when the earlier margin screen is inactive and the previous stages still predict machine. It requires mean layout probabilities of at least 0.80 and 0.50 from the earlier and new detectors respectively. At least one new content margin must have positive mean, and the mean predicted probability of human writing must reach 0.80. The runtime decision is in `review.py`.

## Provenance and checks

The export retains the training calculations and replaces the experiment cache with aligned arrays. This check verified historical feature equality on one development passage per fold and checked all 5,400 rows of neural margin inputs. It did not rerun the fit or measure new performance. The following SHA-256 digests identify the original sources before the extraction.

| Source role | SHA-256 |
|---|---|
| Content and reflow | `338976040b7d07eeb6d6217bd459c4dd453b47878da3e44625729f489cb403ac` |
| Feature preparation | `7bc098c8794cf6a47d3829f9e37111cd9818b9cfc120c02eecf8df99bd877a53` |
| Specialist fitting | `8789cf14694ea251c8b4471a0519138cf1720ded27413220f16604c79403c7bf` |
| Margin order | `f8104c205334ea71a45cde7b47aa27a3aa11011fae9a397ba92ab394a95c68c4` |
| Reviewer fitting | `8a0e8ad06a6f7c7ffa0da9cfb7bfd2247f0aab7913bcd29e1b5fecd6283fab66` |
| Logistic estimator | `2eda39ecdba03a6751c7c4b7640fa98d17cf2faec3e930567c75cb79f4590461` |
| Sample weights | `f165598a8ba3e01e1c5f75b90e747d7f3b61cf087d8a58ca4b66c88391fd4663` |
| Final refit | `e5ec2dba3cc77ba7ec37cec1da558099d1c36fca264fb2b9da4567829584c73b` |
