"""Build the Chinese training panel from five source-held-out committees."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from train_chinese import prepare


def assemble(meta, states, scores, blocks):
    """Each block supplies full-development indices and two held-out score pairs."""
    n = len(meta)
    ix = np.flatnonzero(meta["lang"] == 2)
    panel = {"ix": ix}
    for name in ("raw", "cal"):
        a = states[name]
        if a.shape != (n, 5):
            raise ValueError(f"Bad state shape for {name}")
        panel[name] = a[ix]
    if scores.shape != (n, 4):
        raise ValueError("Expected general and word scores for both sizes")
    panel["neural"] = scores[ix, :2]
    specialist = np.full((n, 2), np.nan)
    body = np.full((n, 2), np.nan)
    seen = set()
    for k, rows, a, b in blocks:
        if k in seen or k not in range(5):
            raise ValueError("Invalid or repeated fold")
        seen.add(k)
        expected = ix[meta["fold"][ix] == k]
        if not np.array_equal(rows, expected):
            raise ValueError(f"Unexpected held-out row order for fold {k}")
        if a.shape != (len(rows), 2) or b.shape != (len(rows), 2):
            raise ValueError("Expected two margins per specialist and document")
        specialist[rows] = a
        body[rows] = b
    if seen != set(range(5)):
        raise ValueError("Incomplete committee coverage")
    panel["specialist"] = specialist[ix]
    panel["body"] = body[ix]
    prepare(meta, panel)
    return panel


def from_matrices(meta, states, scores, sp, body):
    """Use sp and body immediately after training_specialists.fit_committees."""
    def blocks():
        for k in range(5):
            rows = np.flatnonzero((meta["lang"] == 2) & (meta["fold"] == k))
            x = sp[k]["raw"][rows, :2]
            np.testing.assert_array_equal(x, sp[k]["cal"][rows, :2])
            yield k, rows, x, body[k]["raw"][rows, :2]

    return assemble(meta, states, scores, blocks())


def from_committees(meta, text, directory):
    """Replay only the committee trained without the row's source fold."""
    from review import _margins, feat, lay, norm, pure

    for k in range(5):
        rows = np.flatnonzero((meta["lang"] == 2) & (meta["fold"] == k))
        train = np.flatnonzero((meta["lang"] == 2) & (meta["fold"] != k))
        if set(meta["group"][train]) & set(meta["group"][rows]):
            raise ValueError("Source spans the training and held-out partitions")
        normal, content = joblib.load(directory / f"committee2_{k}.joblib")
        a = np.empty((len(rows), 2))
        b = np.empty_like(a)
        for j, i in enumerate(rows):
            t = text[i]
            a[j] = _margins(norm(t, 2), 2, [normal], lay(t)[None])[0, :2]
            b[j] = _margins(pure(t, 2), 2, [content], feat(t)[None], body=True)[0, :2]
        yield k, rows, a, b


def save(panel, output):
    with Path(output).open("xb") as stream:
        np.savez_compressed(stream, **panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("committees", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.output.exists():
        raise FileExistsError(args.output)

    from training_first.refit import margins
    from training_evidence import passages
    from passage import route

    meta = np.genfromtxt(ROOT / "development.csv", names=True, delimiter=",", dtype=np.int64)
    text = {}
    for i, (item, row) in enumerate(zip(passages(args.train), meta, strict=True)):
        t, label = item
        if row["y"] != int(label == "LGT") or row["lang"] != route(t):
            raise ValueError("Development metadata is out of order")
        if row["lang"] == 2:
            text[i] = t
    obj = SimpleNamespace(y=meta["y"], routes=meta["lang"], fold=meta["fold"])
    q = margins(obj, args.scores)
    with np.load(args.scores / "v23.npz", allow_pickle=False) as states:
        panel = assemble(meta, states, q, from_committees(meta, text, args.committees))
    save(panel, args.output)
    print(f'Exported {len(panel["ix"])} source-held-out Chinese rows.')


if __name__ == "__main__":
    main()
