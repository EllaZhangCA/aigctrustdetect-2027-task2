# Reproducing the Task 2 detector

ZiWenGuiTian classifies a single passage as human or machine written. StateReview is the version used for submission 1185013. Replay uses the frozen parameters. The separate training scripts are described in the [repository guide](README.md). Supply the official data and pretrained backbones locally. Use a trusted copy of the package because the CPU models include serialized Python objects.

## Setup

Run these commands from the directory containing `predict.py`. The reference environment used Windows, a 24 GB GeForce RTX 3090, CPython 3.11 for the CPU process and CPython 3.13 for its CUDA worker. The worker checks the GPU through `nvidia-smi` and uses Windows process controls. Keep assertions enabled.

```powershell
py -3.11 -m venv .cpu
py -3.13 -m venv .gpu
.\.cpu\Scripts\python.exe -m pip install -r cpu.txt
.\.gpu\Scripts\python.exe -m pip install -r gpu.txt
```

The training audits require only the CPU environment. For inference, provide the files listed in `base_files.json`. Use the configuration, tokenizer, shard index and three weight shards of [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) and the Q8_0 file from [Qwen3-14B-GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF). The worker verifies the base file digests. Substituting another quantization changes the computation.

## Inference

The input is a UTF-8 JSON array. Each record needs a unique string `id` and a nonempty string `text`. Choose an unused output path. The command below assumes local copies under `bases` and `data`.

```powershell
$env:PYTHONPATH = $null
$env:GPU_PYTHON = (Resolve-Path .\.gpu\Scripts\python.exe).Path
$env:QWEN4_DIR = (Resolve-Path .\bases\4B).Path
$env:QWEN14_FILE = (Resolve-Path .\bases\Qwen3-14B-Q8_0.gguf).Path
.\.cpu\Scripts\python.exe -I -B -X utf8 predict.py data/2_test.json replay.json
```

The driver checks the 40 fitted files against `weights.json`. It processes one passage at a time and copies the ID to the result after classification. The classifier receives no ID, other passage, group assignment or reference label. The output array follows the input order. Label 0 denotes human writing and 1 denotes generated text. Accept the output only after a clean exit. Check the record count, ID sequence, label types and the printed SHA-256. To compare against a trusted reference, match IDs in order and count label differences separately from differences in JSON formatting.

## Decision path

1. `passage.py` routes the canonical text to Greek, Arabic, Chinese or Latin. A language-specific model uses character statistics, layout and boundary features. Its five fields encode the original and normalized predictions, the initial decision, the detected layout type and a layout risk flag.
2. `networks.py` removes whitespace for both general classifiers. For Arabic it also evaluates a second view with a single space between words. Columns follow the order general 4B, general 14B, Arabic 4B, Arabic 14B. Each column holds the margins of five fold models. The 4B backbone uses BF16. The 14B loader reconstructs projections from Q8_0 and uses NF4 for most linear weights. Each model applies rank-16 updates to the final feed-forward block.
3. `policy.py` screens challenges in each direction. `review.py` handles further Arabic and Chinese challenges where the general margin gates are inactive. It checks normalized text, alphabetic content and evidence of reformatting. Chinese review considers sentence breaks. Arabic review includes recurring word endings and approximate cadence. The cadence calculation scores repeated endings at plausible intervals in the word sequence. It does not assign a poetic meter.
4. `action.py` uses twelve positions after the last self-attention operation and before the last feed-forward block. The worker takes positions throughout the passage, in spans of 896 tokens with up to 128 preceding tokens. It pads each span to a multiple of 32. The residual widths are 2,560 and 5,120. One readout uses the normalized mean and final position. The other uses the difference between halves, mean absolute adjacent change and standard deviation. Both use the same position vectors.
5. A script-specific logistic model combines the initial decision, margins and two readouts. It averages the five fold probabilities. A change requires at least 0.80 mean probability for the opposite label and both mean readout margins strictly favoring that label. The driver keeps any change previously approved in step 3. Otherwise it accepts the residual decision. A failure of the inference process invalidates the run.

## Training data and rule audit

The release contains 20,000 pairs and 24,000 distinct passages in 3,994 related-source groups. The development portion contains 21,600 passages in 3,597 groups. The first-stage classifier was finally fitted with all training groups, including the 397 groups previously set aside. Those groups cannot serve as an independent validation set for the fitted system. The adapters, review models and residual readouts used development sources. Fold assignments kept related sources together. The internal validation runs fitted the readout calibration on inner held-out scores after excluding the evaluation fold. Repeated layout views of the same sources do not supply additional independent validation data.

Run both audits against the unmodified training release. Each checks the file digest and uses `development.mask`, which has one bit per training pair in the original order. The reader skips excluded pairs before decoding their JSON objects and counts each distinct development text once. Neither audit performs inference or loads fitted weights.

```powershell
.\.cpu\Scripts\python.exe -I -B -X utf8 training_evidence.py data/2_train.json
.\.cpu\Scripts\python.exe -I -B -X utf8 extra_evidence.py data/2_train.json --out extra.json
```

The first command reports aggregate counts and ranges for all four scripts. The second verifies the mask digest and checks the expected 900 human and 4,500 generated passages per script. It reports the additional Arabic and Chinese features by class. Omit `--out` to print JSON. The file option requires a new path.

| Field | Scope | Column order |
|---|---|---|
| `shape` | Both | Normalized length, alphabetic-body length, nonempty line count, normalization changed the text, at least three nonempty lines |
| `boundary` | Both | 23 values from `passage.boundary` on the normalized passage |
| `line` | Both | 118 values from `review.lay` on the original passage |
| `body_boundary` | Chinese | 23 boundary values on alphabetic content |
| `layout` | Chinese | 21 line-length, punctuation and indentation measures from `review.feat` |
| `sentence` | Chinese | One indicator from `review.sentence` |
| `word`, `meter`, `layout` | Arabic | 175 word and diacritic measures, 221 recurrence measures and 44 layout measures in `prosody.py` order |

Both reports give per-column nonzero counts and ranges. The specialist report also gives means. These statistics describe original development texts, including passages where a review gate would be inactive. They do not estimate how often a classifier changes its decision. Learned vocabulary weights, model margins and residual tensors are outside this rule audit. No individual text or ID appears in its output.

As a check on the split and text handling, the Chinese sentence indicator fired on 630 of 900 human passages and 2,537 of 4,500 generated passages. Among Arabic passages, all 900 human passages and 4,497 of 4,500 generated passages had at least three nonempty lines.

## Reproduction limits

The fitted files support replay of the decision path. They do not reconstruct training or the original cross-validation scores. Keep the pinned dependencies, tokenizer, window positions and one-passage batch size. Reduced-precision GPU kernels can produce small changes in margins, particularly near a decision threshold. A match on aggregate feature summaries alone cannot establish equality of individual scores or final labels.
