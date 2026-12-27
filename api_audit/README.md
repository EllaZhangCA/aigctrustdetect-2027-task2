# Task 2 API use and scope of the audit

**StateReview ran locally.** The submitted detector made no external model calls. It used a local first-stage classifier, Qwen3 4B and 14B classifiers, language-specific review models and linear readouts of the two backbones. It needs neither an API key nor saved API replies. No API predictions, prompts or demonstration examples are inputs to this inference procedure.

Earlier development experiments evaluated an external classifier as a possible second reader. They used GPT-6.3 Astra on the development portion of the official training release. We retained those experiments separately. The final system does not use their fitted review models. The historical experiments informed development, so their evaluation data should not be treated as an independent test of subsequent choices.

## Evidence

The submitted run's dependency inventory lists 40 fitted artifacts, 169 source files and 38 supporting records. We checked the source digests and matched all 40 fitted files to the original frozen bundle. The public export subsequently replaced literal vocabulary keys in eleven files, as documented in the [export check](../checks/model_export.json). The run inventory contains no dependency on historical API records. This evidence covers the recorded dependency chain. We did not capture network traffic or audit the entire service account.

The accompanying CSV summarizes **2,654 distinct completed service responses**. It contains one row per response, sorted by numerical metadata rather than call order. Identical rows can represent distinct calls. The columns are series, condition, HTTP status, input tokens and output tokens. The recorded totals are 2,188,152 input and 40,852 output tokens. All requests specified the default service tier, low reasoning effort, a 768-token output limit, an empty tool list and disabled response storage. Each response returned HTTP 200 and a valid short classification code.

| Series | Development comparison | Conditions and counts | Calls |
|---:|---|---|---:|
| 1 | Classical Arabic pilot | 1 × 57, 2 × 19 | 76 |
| 2 | Classical Arabic extension | 1 × 809, 2 × 7 | 816 |
| 3 | Classical Arabic demonstration controls | 1 × 159, 3 × 159, 4 × 159 | 477 |
| 4 | Classical Chinese prompt comparison | 5 × 375, 6 × 51, 7 × 77 | 503 |
| 5 | Classical Chinese follow-up | 7 × 39 | 39 |
| 6 | Classical Chinese light-edit assessment | 8 × 206 | 206 |
| 7 | Classical Chinese error analysis | 7 × 168 | 168 |
| 8 | Chinese layout and Ancient Greek normalization | 7 × 335, 9 × 31, 10 × 3 | 369 |

Conditions 1 and 2 used the original Arabic text and a version with whitespace collapsed. Conditions 3 and 4 used four labeled training examples, either organized into two related pairs or reordered to break the pairing. Condition 5 removed whitespace from Chinese text. Condition 6 also removed punctuation. Conditions 7 and 8 used the whitespace-free text with an alternative instruction about light editing. Condition 8 requested an extra suspicion rating. Conditions 9 and 10 used the original Greek text and Unicode NFC normalization.

## Checking the organizer copy

The separate organizer file `development_calls.json` contains redacted development request records, shared settings, instruction templates, example fingerprints, short response codes and usage counts. Each input fingerprint is SHA-256 over the UTF-8 passage after applying its specified transformation. The example fingerprints refer to unmodified labeled training passages. The verifier reconstructs each request from the official development split and compares its digest after sorting JSON keys and serializing compact UTF-8. It then compares the metadata with the public CSV. It makes no service calls.

Extract the [organizer archive](../organizer/) into `private/`. Run the following command from the repository root in the CPU environment.

```powershell
python -I -B api_audit/verify_requests.py private/2_train.json private/development_calls.json
```

The check covered all 2,654 requests and 1,272 labeled example occurrences. Repeated examples count once per appearance. The organizer log omits transport headers, account and request identifiers, timestamps and internal service metadata.

## Verification and disclosure limits

We checked the training release digest and the development mask before decoding eligible training records. We matched each recorded input to a development passage under its specified transformation. We also verified the labels and texts of the examples in all 318 demonstration requests. The check establishes training-set membership of the inputs. It does not establish that a passage is unique after normalization. Some experiments queried the same passage under several conditions. Reuse of an existing reply added no service call.

The CSV excludes source passages, demonstration texts, prompts, generated content, response identifiers, timestamps and account metadata. It supports checking call counts and token totals. It cannot reconstruct individual prompts or independently authenticate the service records. The unredacted development records remain private. The audit covers archived completed responses and makes no claim about transport attempts for which there is no record.
