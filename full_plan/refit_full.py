"""Train the first classifier on the full official release and its fixed component plan."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training_first")]

PLAN_SHA = "0dd2a608fe2a0f2bb14e95e607a844ec9746b1f3493be7e0c3106bbc33e26544"
TRAIN_SHA = "260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840"


def plan():
    data = (HERE / "pairs.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != PLAN_SHA:
        raise ValueError("Unexpected component plan")
    rows = csv.DictReader(io.StringIO(data.decode("ascii")))
    if rows.fieldnames != ["group", "fold"]:
        raise ValueError("Expected two columns")
    pairs = [(int(row["group"]), int(row["fold"])) for row in rows]
    if (
        len(pairs) != 20000
        or len(set(pairs)) != 3994
        or len(dict(pairs)) != 3994
        or set(f for _, f in pairs) != set(range(5))
    ):
        raise ValueError("Invalid groups or folds")
    return pairs


def prepare(path, pairs):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("Requires the unmodified official training file")
    # Insertion order is also the tie-breaker for lexical feature selection.
    seen = {}
    for row, (group, fold) in zip(json.loads(raw), pairs, strict=True):
        for label, key in enumerate(("HWT", "LGT")):
            record = (label, group, fold)
            if seen.setdefault(row[key], record) != record:
                raise ValueError("Conflicting label, source or fold for repeated text")
    if len(seen) != 24000:
        raise ValueError("Unexpected number of distinct passages")
    labels, groups, folds = zip(*seen.values())
    return list(seen), labels, groups, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    pairs = plan()
    if args.train is None:
        print("Verified 20,000 pairs in 3,994 source components and five folds.")
        return
    if args.output is None or args.output.exists():
        parser.error("Provide an unused output path")
    from fit_first import fit_first
    import joblib

    text, labels, groups, folds = prepare(args.train, pairs)
    bundle = fit_first(text, labels, groups, folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        joblib.dump(bundle, stream, compress=3, protocol=5)


if __name__ == "__main__":
    main()
