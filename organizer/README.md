# Task 2 verification files

Download [ZiWenGuiTian-1185013.7z](ZiWenGuiTian-1185013.7z) with **Download raw file**, or use the copy in a normal Git checkout. The archive is encrypted to keep training passages and test identifiers accessible only to the organizers and the submitting team. The password is in the submission email.

Archive SHA-256 `8a4163fed830dc3b0668f1a6cc712fcdea9d25aaf0664453473f8edbbf365580`

Extract the four files into a new `private/` directory at the repository root. In 7-Zip, enter the password when prompted. Do not commit the extracted files.

| File | Contents |
|---|---|
| `prediction.json` | Exact bytes from CodaBench submission 1185013, with 7,031 predictions in original order |
| `2_train.json` | Unmodified official Task 2 training release |
| `development_calls.json` | Redacted log of 2,654 completed API calls from development on training passages |
| `SHA256SUMS.txt` | SHA-256 digests of the three JSON files |

Use the CPU environment from the [technical overview](../TECHNICAL.md). From the repository root, run the following commands.

```powershell
python -I -B verify.py --training private/2_train.json --prediction private/prediction.json
python -I -B api_audit/verify_requests.py private/2_train.json private/development_calls.json
```

The first command checks file digests, record structure and the model inventory. The second reconstructs the development requests from the official training file and checks their digests. See the [API audit](../api_audit/) for its scope. The final test run used no external API.

For an independent replay, use the official test file and the [inference instructions](../TECHNICAL.md#inference). Then compare the output against the submitted file.

```powershell
python -I -B verify.py --prediction private/prediction.json --replay replay.json
```
