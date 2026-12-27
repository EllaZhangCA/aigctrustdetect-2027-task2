# Full training assignment

`pairs.csv` contains one row per pair in the original Task 2 **training** release, preserving release order. The two integer fields give the internal connected-component number and its final training fold. A component number is the root of a union-find structure on first-occurrence passages. It is used to seed training augmentations. The table contains no official identifiers, passages or passage hashes.

The original source assignment joined paired texts, normalized duplicates and near duplicates. Of 3,994 components, 3,597 retain their development fold. For the remaining 397, the final classifier assigned one fold per component using `np.random.default_rng([271127, group]).integers(5)`. The resulting five folds have 815, 789, 801, 796 and 793 components. These are training folds only. The full model has seen all of these sources.

From the repository root, verify the assignment with the first command. It needs only the standard library. The second command requires the CPU environment and the unmodified official training file.

```powershell
python -I -B full_plan/refit_full.py
python -I -B full_plan/refit_full.py data/2_train.json private/full23.joblib
```

The fitter deduplicates exact strings in first-occurrence order, reading HWT then LGT for each pair. Repeated passages must agree on class, group and fold. It calls `training_first/fit_first.py` on all 24,000 distinct training passages, rebuilding the linear classifier and language tables that the original deployment reused. This path has not been verified to reproduce the archived full model numerically. Use the frozen parameters to replay predictions. Use the development plan and its held-out states for policy calibration.
