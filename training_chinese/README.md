# Chinese review models

`train_chinese.py` fits the two Chinese review stages used by `Review._chinese` in `review.py`. Fitting requires NumPy, scikit-learn and joblib. For export, use the CPU environment for the [specialists](../training_specialists/README.md). Run the following from the repository root after producing the upstream features and committees.

```sh
python training_chinese/export.py train.json scores committees chinese_oof.npz
python training_chinese/train_chinese.py --features chinese_oof.npz --check-only
python training_chinese/train_chinese.py --features chinese_oof.npz --output fitted_chinese
```

The export command reads the original training file through the development mask. The `scores` directory must contain `v23.npz` from [refit.py](../training_first/refit.py) and the general and word score files for both model sizes and all five folds. The command reuses the index and training-set checks in `refit.margins`. The `committees` directory must contain `committee2_0.joblib` through `committee2_4.joblib` from [train_specialists.py](../training_specialists/train_specialists.py). Only load trusted model files. Export scores each passage with its own held-out committee. It fits no models and refuses to overwrite an existing archive.

When those training matrices are still in memory, skip the export command and pass the two arrays returned by `fit_committees` directly to the bridge. Here `states` is the mapping loaded from `v23.npz` and `scores` is the matrix returned by `refit.margins`.

```python
import numpy as np
from training_chinese.export import from_matrices, save

meta = np.genfromtxt("development.csv", names=True, delimiter=",", dtype=np.int64)
save(from_matrices(meta, states, scores, sp, body), "chinese_oof.npz")
```

The command uses single-document scores as in the historical Chinese refit. The in-memory route uses batched specialist outputs. Small floating-point differences are possible, especially in the linear classifier.

The output directory must be new. It receives `judges35.joblib`, `judges36.joblib` and two CSV files with source counts and fit diagnostics.

## Required development features

Use `development.csv` without reordering or renumbering its groups. For each of the five folds, the upstream models must exclude all sources in that fold. Take their predictions for its held-out Chinese documents, then restore the original row order. A mean over five models would include models trained on the target source. Keep the original score scales.

The NPZ archive must contain these numeric arrays, all in the same order.

| Key | Shape | Meaning |
| --- | --- | --- |
| `ix` | (5400,) | Zero-based row positions where `lang == 2` in the full metadata. |
| `raw` | (5400, 5) | Upstream state on the original document. Column 2 is the binary decision, with 0 for human and 1 for generated. |
| `cal` | (5400, 5) | Matching state on the historical formatting perturbation. Only column 2 is used in either view. |
| `specialist` | (5400, 2) | Normalized-text tree raw margin followed by the linear model's decision score. |
| `body` | (5400, 2) | Tree and linear margins on the string of alphabetic characters with whitespace and punctuation removed. |
| `neural` | (5400, 2) | General 4B and 14B held-out scores in this order. |

Positive specialist, body and neural margins favor generated text. The original refit reused those three pairs across both views. Only the upstream state can differ between views. The Arabic word channels never enter the Chinese vectors.

## Fitting procedure

The first stage uses cases in which exactly one of the two trees favors changing the decision. It orients six scores toward the proposed label and adds eight interaction features. Each document shares one unit of weight across its qualifying views. The full fit and five leave-one-fold-out fits use separate logistic regressions for each direction. Each needs at least five sources with successful changes and five with harmful changes. A second regression uses ten features without the neural scores. A proposer qualifies only if successful sources with no harm outnumber harmful sources and number at least five, including after each fold deletion. The saved profiles retain the original sorted neural margins for compatibility. Deployment reads only the eligibility flag from these profiles.

The next stage fits a human classifier on six sign-reversed scores. Within each source, human and generated examples each receive one unit of total weight. Half the generated weight is assigned uniformly and half is split among the generated examples with the most positive votes for human. The deployed classifier uses the full fit and five fits each omitting one deterministic source bucket. The original bucket hash depends on the integer group identifiers. The script retains the additional diagnostic fits from training.

## Scope and provenance

The historical out-of-fold score archive is not distributed here. The export step rebuilds its six inputs from the upstream training artifacts. The metadata and these scripts alone cannot train the complete system from raw documents. Structural checks cover row positions, dimensions, finite values, binary decisions and source separation in the metadata. They cannot certify how a supplied model or score was produced. The bridge was checked with synthetic score arrays and the development metadata. Full numerical agreement with archived models remains unverified.

`source_hashes.json` records SHA-256 digests of the original training files and the extracted symbols. The two refit drivers document the upstream input convention. The extraction replaces their file access with the NPZ interface, passes metadata explicitly and renames functions that shared names across modules.
