"""Regenerate the five out-of-fold state matrices and the direction policy."""

import argparse
import csv
from pathlib import Path
import sys
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from types import SimpleNamespace
import numpy as np
import joblib
from training_evidence import passages
from passage import replay, route
from fit_first import design, fit
from fit_policy import fit_policy


def reflow(text, r):
    """Reflow at 53 characters, extending to word boundaries outside Chinese."""
    s = (" " if r != 2 else "").join(text.split())
    chunks = []
    i = 0
    while i < len(s):
        end = min(i + 53, len(s))
        if r != 2 and end < len(s):
            cut = s.find(" ", end)
            end = cut if cut >= 0 else len(s)
        chunks.append(s[i:end])
        i = end + int(r != 2)
    return "\n".join(chunks)


def make_states(d):
    plan = design(d)
    states = {key: np.full((len(d.y), 5), -1, int) for key in ("raw", "cal")}
    for b in range(5):
        tr = np.flatnonzero(d.fold != b)
        ev = np.flatnonzero(d.fold == b)
        assert set(d.group[tr]).isdisjoint(d.group[ev])
        lin, heads = fit(d, tr, d.fold, *plan)
        for r in range(4):
            ix = ev[d.routes[ev] == r]
            ts = [d.text[i] for i in ix]
            states["raw"][ix] = replay(ts, r, lin, heads[r])
            states["cal"][ix] = replay([reflow(t, r) for t in ts], r, lin, heads[r])
        del heads, lin
    assert all(np.all(x >= 0) for x in states.values())
    return states


def margins(d, directory):
    q = np.zeros((len(d.y), 4))
    for b in range(5):
        for j, kind in enumerate(("general", "word")):
            mask = d.routes == 1 if j else np.ones(len(d.y), bool)
            for m, size in enumerate((4, 14)):
                with np.load(
                    directory / f"{kind}{size}_fold5{b}.npz", allow_pickle=False
                ) as z:
                    np.testing.assert_array_equal(
                        z["ix"], np.flatnonzero(mask & (d.fold == b))
                    )
                    np.testing.assert_array_equal(
                        z["train"], np.flatnonzero(mask & (d.fold != b))
                    )
                    q[z["ix"], 2 * j + m] = z["score"]
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policy", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    with (ROOT / "development.csv").open(encoding="utf-8-sig", newline="") as f:
        plan = list(csv.DictReader(f))
    text = []
    rows = []
    for (t, label), row in zip(passages(args.train), plan, strict=True):
        y, g, r, b = (int(row[k]) for k in ("y", "group", "lang", "fold"))
        assert y == int(label == "LGT") and r == route(t)
        rows.append([y, g, r, b])
        text.append(t)
    y, g, r, b = np.asarray(rows).T
    assert len(y) == 21600 and len(set(g)) == len(set(zip(g, b))) == 3597
    assert set(b) == set(range(5))
    d = SimpleNamespace(text=text, y=y.astype(np.int32), group=g, routes=r, fold=b)
    args.directory.mkdir(parents=True, exist_ok=True)
    file = args.directory / "v23.npz"
    if not args.policy:
        if file.exists():
            raise FileExistsError(file)
        states = make_states(d)
        with file.open("xb") as stream:
            np.savez(stream, **states)
    else:
        x = margins(d, args.directory)
        length = np.array([len("".join(t.split())) for t in text])
        with np.load(file, allow_pickle=False) as data:
            policy = fit_policy(y, g, r, length, b, data["raw"], data["cal"], x)
        with (args.directory / "policy.joblib").open("xb") as f:
            joblib.dump(policy, f)


if __name__ == "__main__":
    main()
