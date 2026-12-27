# Training order and file dependencies

For verification of the submission use [frozen inference](TECHNICAL.md#inference). The following notes cover a separate fit from the official training release. No test file is used in these steps. Model initialization, preprocessing and checksums are described in [the technical overview](TECHNICAL.md).

## Inputs

Set the two backbone paths and create both Python environments as described in the overview. Run from the repository root. Use new output paths and keep the generated arrays local. The CPU stages use Python 3.11, and the Qwen stages use Python 3.13 with CUDA. The commands below assume PowerShell.

```powershell
$cpu = (Resolve-Path .\.cpu\Scripts\python.exe).Path
$gpu = (Resolve-Path .\.gpu\Scripts\python.exe).Path
& $cpu -I -B verify.py --training data/2_train.json
& $cpu -I -B training_adapter/refit.py data/2_train.json
& $cpu -I -B full_plan/refit_full.py
```

## First-stage and neural scores

The full classifier and the five development fits serve different purposes. Use the full fit only for deployment. The development fits supply held-out first-stage decisions for calibration. Both the supervised and continuation stages for each neural fit exclude the same source fold. The two backbones can run sequentially. Each step must finish successfully before using its files.

```powershell
& $cpu -I -B training_first/refit.py data/2_train.json work
& $cpu -I -B full_plan/refit_full.py data/2_train.json private/full23.joblib
& $gpu -I -B training_adapter/refit.py data/2_train.json --size 4 --out train4
& $gpu -I -B training_adapter/refit.py data/2_train.json --size 14 --out train14
Copy-Item -Path train4/*_fold5*.npz,train14/*_fold5*.npz -Destination work
```

The working directory should contain `v23.npz` and 20 adapter score archives. Leave each backbone's activation arrays under its own output directory. Keep the original row order. All training scripts assume the released grouping and input normalization.

## Directional and language-specific models

```powershell
& $cpu -I -B training_first/refit.py data/2_train.json work --policy
& $cpu -I -B training_specialists/train_specialists.py data/2_train.json work private/specialists
& $cpu -I -B training_chinese/export.py data/2_train.json work private/specialists private/chinese_oof.npz
& $cpu -I -B training_chinese/train_chinese.py --features private/chinese_oof.npz --output private/chinese
& $cpu -I -B training_arabic/train_arabic.py data/2_train.json train4 train14 private/deployment.joblib
```

The Arabic cadence fit reads the released Arabic committees under `weights/`. This preserves the upstream reference for that component. See the [Arabic notes](training_arabic/) before comparing refits.

## Residual review

```powershell
& $cpu -I -B training_review/train_review.py --metadata development.csv --adapters train4 train14 --margins work --check-only
& $cpu -I -B training_review/train_review.py --metadata development.csv --adapters train4 train14 --margins work --output private/readouts
```

The fitting scripts separate the calculations from the original job scheduler and experiment caches. They cover deployment components. They do not rerun the full research history or reproduce the validation experiments in the [logs](logs/). Checks on training inputs, synthetic cases and selected archived outputs are described alongside the individual scripts. We did not run a new full training cycle to establish numerical identity. Refitting on a different software or hardware stack can change individual scores. Do not mix newly trained files with the frozen submission files.
