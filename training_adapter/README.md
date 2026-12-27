# Final projection adapters

This component covers the 20 classifiers used for Task 2. Each of two frozen Qwen backbones has five general classifiers and five Arabic classifiers. The held fold runs from 0 through 4. The final inference process loads the continued weights under `RL`. The supervised parent is retained in the same checkpoint.

## Inputs and commands

From the repository root, supply the unmodified official training JSON. The check below uses only the Python standard library. It verifies the release digest, the 21,600 first-occurrence passages retained by `development.mask`, their labels and fold order, the 3,597 source components and the two normalized training inputs. The aligned `development.csv` contains integer columns group, fold, lang and y. The first occurrence of each distinct text in the retained pairs sets the order, processing HWT before LGT.

```powershell
python -I -B training_adapter/refit.py data/2_train.json
```

For fitting, use the CUDA environment specified in `gpu.txt` and set `QWEN4_DIR` and `QWEN14_FILE` as in the technical overview. The driver uses the repository's `networks.py`, model digests and hardware checks. Run one backbone at a time and specify a new output directory for each.

```powershell
python -I -B training_adapter/refit.py data/2_train.json --size 4 --out train4
python -I -B training_adapter/refit.py data/2_train.json --size 14 --out train14
```

Outputs include supervised and continued weights, fit summaries, held-fold score arrays and private training features. General features have 21,600 rows. Arabic features have 5,400 rows in the same relative order. Each row has 12 slots of width 2,560 or 5,120, stored as unsigned 16-bit representations of BF16. The score archives use absolute development indices. Keep generated files outside version control.

## Training objective and scope

The model reads the residual after the last attention operation. The supervised fit trains rank-16 updates to three feed-forward projections and a binary classifier on normalized mean and final-position features. The three epochs use human and machine weights 3.0 and 0.6. A further pass uses four peer draws to estimate the macro-F1 difference between predicting machine and human, with a KL penalty of 0.25 against the supervised parent. The seed is 261223 + 100 times the backbone size + 50 + held fold. The continuation adds 270000. Optimizer settings and the exact objective are in `objective.py`.

The driver replaces the original cache and job scheduler. It encodes only the 5,400 Arabic inputs used by the final fits. The original encoding job also cached other layout views and deduplicated identical normalized strings before indexing back into those 5,400 rows. Different padding groups or CUDA kernels may change floating-point results. The exported wrapper was checked on CPU for syntax and training input alignment. Its full GPU fit has not been repeated. This component excludes earlier classifiers, residual calibration and later review policies.

## Source provenance

SHA-256 digests refer to the original training programs, before extraction of these functions. The supervised and continuation functions retain the original calculations. The continuation now calls the local reward and hardware check directly.

| Original role | SHA-256 |
|---|---|
| General extraction | `5ddddbfeb115a7ded562dc4ba21478f5e7f9870eebfaccec0860ae7d05fae86e` |
| Word-preserving extraction | `b6f71567fdca3679cd371a64b052dddeaf3249f4d766b10a8959a9f6db87be06` |
| Supervised adapter fit | `7ab10af96a7617a480d789da6a249d983c7149b2f2964966f59a7f1c4e5fd147` |
| Binary reward | `30c1a54e832b25202db441f6b81da92a796466b8873c66af489d930eb6aac724` |
| Final folds and continuation | `4ffecd4d02bffcfb4bb2b1ebcb984eece0a74edff67200b5f0d756dab40a05e6` |
