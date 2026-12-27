# ZiWenGuiTian

**AIGCTrustDetect at COLING 2027 · Shared Task 2 · Submission 1185013**

StateReview is the version of ZiWenGuiTian used to classify 7,031 passages in Ancient Greek, Classical Arabic, Classical Chinese and Latin. The detector starts with a character and layout classifier. It revisits a decision when the passage offers sufficient evidence for the opposite label. A final check reads two summaries of intermediate activations from Qwen3 4B and 14B. It can change the initial decision only when both summaries agree on the direction and the mean probability for that direction reaches 0.80. An earlier approved correction takes precedence.

## Organizer files

The [organizer directory](organizer/) contains an encrypted archive with the exact submitted predictions, official training release, redacted development API records and checksums. The password is provided privately to the Task 2 organizers. The code, fitted files, [technical overview](TECHNICAL.md) and [execution logs](logs/) are available directly in this repository.

## Replay

The [technical overview](TECHNICAL.md) gives the environment, backbone revisions, commands, feature definitions and decision rules. The [40 fitted parameter files](weights/) are included. The replay needs the original two pretrained backbones, Windows and a CUDA GPU. It runs locally, one passage at a time. No API key, stored reply, training data or other test passage is needed to classify a passage.

1. Obtain the [official Task 2 data](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2). Keep the [training release](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_train.json) and [test release](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/2_test.json) under `data/` without reformatting the JSON.
2. Check the file digests before loading any serialized model. Use the [inference command](TECHNICAL.md#inference) to write a new `replay.json`.
3. Compare the output with the [submission record](checks/submission.json). The SHA-256 of `prediction.json` from the final submission is `cb11ee6e2e102e9938693569caf2f9607e7a234116c9c5e2ccf4c71a00519b1d`. For a row-by-row check, extract the [organizer archive](organizer/) to `private/` first.

The verifier runs with Python 3.11 or later using only the standard library. Each file argument is optional. Given a reference and a replay, it checks the ID sequence and counts label differences even if the JSON formatting differs.

```powershell
python -I -B verify.py
python -I -B verify.py --training data/2_train.json --test data/2_test.json
python -I -B verify.py --prediction private/prediction.json --replay replay.json
```

## Training and evidence

[Training order and commands](TRAINING.md) describe the inputs for each component and how the fitted stages connect.

The only task corpus was the official Task 2 training release. It contains 20,000 pairs and 24,000 distinct passages. The [full source plan](full_plan/) records the 3,994 connected components used for the final first-stage fit. The adapter and reviewer fits used 21,600 distinct passages from 3,597 development components. [The mask](development.mask) selects pairs, and [the development table](development.csv) gives the component, fold, script and label in first-occurrence order. These tables contain internal integer indices. Neither table is read during inference.

| Component | Code and records |
|---|---|
| First-stage classifier and directional cutoffs | [Initial fits](training_first/), [full refit](full_plan/), [80 threshold records](logs/direction_cuts.csv) |
| Supervised adapter training and macro-F1 continuation | [Training code](training_adapter/), [20 fold records](logs/adapter_fit.csv) |
| Review of Arabic and Chinese passages | [Shared committees](training_specialists/), [Chinese review](training_chinese/), [Arabic cadence](training_arabic/) |
| Residual readouts and final calibration | [Fitting code](training_review/), [fold diagnostics](logs/state_diagnostics.csv), [comparisons](logs/state_results.csv) |
| Execution and threshold selection | [Log descriptions, provenance and limitations](logs/), [inference run](checks/execution.json) |
| Earlier API experiments on training passages only | [Scope, redacted logs and verification](api_audit/) |

Each training directory documents its inputs. Rebuilding upstream scores and hidden states takes separate fitting runs. We verified the directional policy refit against archived development inputs. Its [thresholds and both fitted regressions](training_first/policy_check.json) matched exactly. We have not repeated the complete training pipeline from the extracted scripts. Use the included fitted files for replay. The comparison scores in this repository are internal development results.

## Verification scope

The original portable implementation matched the research pipeline on [20 development cases and four repeat checks](checks/original_replay.json). For this release we replaced literal vocabulary entries with SHA-256 lookup keys in eleven serialized files. The lookup includes the feature block and retains the same column order. Short words may still be recognizable by guessing. [Export checks](checks/model_export.json) covered 2,522 entries and identical serialization of 90 tree ensembles. [CPU comparisons](checks/cpu_parity.json) on 24 development passages covered 48 first-stage decisions, 24 committee comparisons and 96 reviews with simulated neural margins. All matched. These checks did not repeat the entire GPU run on the test set.

To check the CPU components with the environment from `cpu.txt`, run the following from the repository root.

```powershell
python -I -B -m unittest discover -s tests -v
python -I -B training_review/test_train_review.py -v
python -I -B training_first/smoke.py
python -I -B training_specialists/smoke.py
python -I -B full_plan/refit_full.py
python -I -B training_adapter/refit.py data/2_train.json
```
