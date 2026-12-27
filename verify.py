"""Check release files, run records and optional organizer copies with Python 3.11+."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_table(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_release(files):
    models = json.loads((ROOT / "weights.json").read_bytes())
    require(len(models) == 40, "Unexpected parameter count")
    for name, expected in models.items():
        require(Path(name).name == name, "Invalid filename")
        require(digest(ROOT / "weights" / name) == expected, name)
    for name in ("development.mask", "development.csv"):
        require(digest(ROOT / name) == files[name], name)
    plan = read_table("development.csv")
    require(len(plan) == 21600, "Development size")
    groups = {}
    for row in plan:
        group, fold = row["group"], int(row["fold"])
        require(fold in range(5) and groups.setdefault(group, fold) == fold, "Fold overlap")
    require(len(groups) == 3597, "Source count")
    adapters = read_table("logs/adapter_fit.csv")
    require(len(adapters) == 20, "Adapter count")
    keys = set()
    for row in adapters:
        name = f"{row['view']}{row['size_B']}_fold5{row['fold']}.pt"
        require(models[name] == row["weights_sha256"] and int(row["overlap"]) == 0, name)
        keys.add(name)
    require(len(keys) == 20, "Repeated adapter")
    cuts = read_table("logs/direction_cuts.csv")
    keys = set()
    for row in cuts:
        size, fold, lang, target, n, rank = (
            int(row[key]) for key in ("size_B", "fold", "route", "target", "negative_cases", "rank")
        )
        require(size in (4, 14) and fold in range(5) and lang in range(4)
                and target in (0, 1), "Threshold index")
        require(rank == (n + 1) // 100 and float(row["strict_cut"]) >= 0, "Threshold rank")
        keys.add((size, fold, lang, target))
    require(len(keys) == len(cuts) == 80, "Threshold coverage")
    calls = read_table("api_audit/requests.csv")
    counts = tuple(sum(int(row[k]) for row in calls) for k in ("input_tokens", "output_tokens"))
    require(len(calls) == 2654 and counts == (2188152, 40852)
            and all(row["http_status"] == "200" for row in calls), "Development API totals")
    print("Verified 40 parameter files, 3,597 groups, 20 adapter records, 80 cutoffs and API totals.")


def predictions(path, count):
    rows = json.loads(path.read_bytes())
    require(type(rows) is list and len(rows) == count, "Prediction count")
    seen = set()
    for row in rows:
        require(type(row) is dict and set(row) == {"id", "label"}, "Prediction fields")
        require(type(row["id"]) is str and row["id"] not in seen, "Invalid or duplicate ID")
        require(type(row["label"]) is int and row["label"] in (0, 1), "Invalid label")
        seen.add(row["id"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "test", "prediction", "replay"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "checks/submission.json").read_bytes())
    files = manifest["sha256"]
    check_release(files)
    for path, name in ((args.training, "2_train.json"), (args.test, "2_test.json"),
                       (args.prediction, "prediction.json")):
        if path is not None:
            require(digest(path) == files[name], "SHA-256 mismatch for " + name)
            print("Exact match for", name)
    if args.prediction:
        reference = predictions(args.prediction, manifest["rows"])
    if args.replay:
        replay = predictions(args.replay, manifest["rows"])
        same = digest(args.replay) == files["prediction.json"]
        print("Replay matches submitted bytes:", same)
        if args.prediction:
            require(all(x["id"] == y["id"] for x, y in zip(reference, replay)), "ID order differs")
            delta = sum(x["label"] != y["label"] for x, y in zip(reference, replay))
            print("Label differences:", delta)
            require(delta == 0, "Replay labels differ")
        else:
            require(same, "Replay bytes differ. Supply --prediction for a row comparison.")


if __name__ == "__main__":
    main()
