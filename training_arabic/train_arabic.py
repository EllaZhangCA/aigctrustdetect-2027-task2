"""Train the Arabic word and cadence models and their out-of-fold reviewer."""

from pathlib import Path
import os
import sys
import argparse
import hashlib
import json

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
import prosody
import review
from training_adapter.refit import prepare, passages
from training_review.train_review import assemble_margins, check_partition


def distort(t, seed):
    words = t.split()
    rng = np.random.default_rng(seed)
    result = []
    i = 0
    while i < len(words):
        n = int(rng.integers(3, 19))
        result.append(" ".join(words[i : i + n]))
        i += n
    return "\n".join(result)


def learn_vote(x, truth, layout=False):
    m = LGBMClassifier(
        n_estimators=65 if layout else 155,
        learning_rate=0.065,
        num_leaves=10,
        max_depth=5,
        min_child_samples=16,
        reg_lambda=2.0,
        colsample_bytree=0.82,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        n_jobs=1,
        random_state=713037 + int(layout),
    )
    return m.fit(
        x, truth, sample_weight=None if layout else np.where(truth == 1, 3.0, 0.6)
    ).booster_


def fit(ft, tr, y):
    ids = ft["raw"][tr]
    assert np.array_equal(ft["owners"][ids], tr)
    target = (y[tr] == 0).astype("i1")
    pair = np.vstack((ft["lay_raw"][tr], ft["lay_fake"][tr]))
    return (
        learn_vote(ft["word"][ids], target),
        learn_vote(ft["meter"][ids], target),
        learn_vote(pair, np.repeat([0, 1], len(tr)), True),
    )


def one_vote(model, word, meter, layout):
    return np.column_stack(
        [
            m.predict(x, raw_score=k < 2, num_threads=1)
            for k, (m, x) in enumerate(zip(model, (word, meter, layout)))
        ]
    )


def logistic():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, solver="lbfgs", max_iter=500, tol=1e-8),
    )


def fit_logit(x, y1, w):
    m = logistic().fit(
        x, y1, standardscaler__sample_weight=w, logisticregression__sample_weight=w
    )
    assert m[-1].n_iter_[0] < 500
    return m


ALLOW = {
    "main": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    "no_word": [1, 2, 3, 4, 5, 6, 7, 8],
    "no_meter": [0, 2, 3, 4, 5, 6, 7, 8],
    "no_qword": [0, 1, 2, 3, 4, 5, 6],
    "new_only": [0, 1],
}


def gather(votes, sp, body, q):
    # Last two columns are layout votes and do not enter the authorship classifier.
    return np.concatenate(
        (
            votes[..., :2],
            -sp[..., :2],
            -body[..., :1],
            -q,
            sp[..., 2:3],
            votes[..., 2:3],
        ),
        axis=-1,
    )


def judge(x, ix, outer, g, l, y):
    assert (
        len(ix) == len(set(ix))
        and not set(g[ix]) & set(g[outer])
        and (l[ix] == 1).all()
    )
    assert np.isfinite(x).all()
    t = (y[ix] == 0).astype(int)
    _, u = np.unique(g[ix], return_inverse=True)
    counts = np.bincount(2 * u + t)
    assert counts.min() > 0
    weights = (5.0 - 4.0 * t) / counts[2 * u + t]
    models = {k: fit_logit(x[:, v], t, weights) for k, v in ALLOW.items()}
    return models


def read_training(path):
    rows, _, _ = prepare(path, ROOT)
    d = {
        key: np.asarray([int(r[key]) for r in rows])
        for key in ["group", "lang", "y", "fold"]
    }
    check_partition(d["fold"], d["group"])
    text = {i: t for i, (t, _) in enumerate(passages(path, ROOT)) if d["lang"][i] == 1}
    assert len(text) == 5400 and len(set(d["group"][list(text)])) == 900
    return text, d


def features(text, n):
    owners = np.array(sorted(text))
    raw = np.full(n, -1, int)
    raw[owners] = np.arange(len(owners))
    lay_raw = np.zeros((n, 44), np.float32)
    lay_fake = np.zeros_like(lay_raw)
    words = []
    cadences = []
    for i in owners:
        passage = text[i]
        a, b = prosody.content(review.norm(passage, 1))
        words.append(a)
        cadences.append(b)
        lay_raw[i] = prosody.layout(passage)
        lay_fake[i] = prosody.layout(distort(passage, int(i) + 374103))
    word = np.array(words, np.float32)
    meter = np.array(cadences, np.float32)
    assert word.shape == (len(owners), 175) and meter.shape == (len(owners), 221)
    assert all(np.isfinite(x).all() for x in [word, meter, lay_raw, lay_fake])
    return dict(
        owners=owners,
        raw=raw,
        word=word,
        meter=meter,
        lay_raw=lay_raw,
        lay_fake=lay_fake,
    )


def old_votes(text, fold, indices, expected):
    path = ROOT / "weights" / f"committee1_{fold}.joblib"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected[path.name]
    m, m1 = joblib.load(path)
    ss = np.empty((len(indices), 3))
    bs = np.zeros((len(indices), 1))
    for row, i in enumerate(indices):
        t = text[i]
        ss[row] = review._margins(review.norm(t, 1), 1, [m], review.lay(t)[None])[0]
    bs[:, 0] = m1[0].decision_function([review.pure(text[i], 1) for i in indices])
    return ss, bs


def run(training, adapters, output):
    if output.exists():
        raise FileExistsError(output)
    text, d = read_training(training)
    f, l, g, y = (d[k] for k in ("fold", "lang", "group", "y"))
    margins = assemble_margins(None, 1, l, f, adapters)
    assert margins.shape == (5400, 4)
    expected = json.loads((ROOT / "weights.json").read_bytes())
    ft = features(text, len(y))
    bank = []
    parts = []
    order = []
    for k in range(5):
        tr = np.flatnonzero((l == 1) & (f != k))
        ix = np.flatnonzero((l == 1) & (f == k))
        assert set(g[tr]).isdisjoint(g[ix])
        ss, bs = old_votes(text, k, ix, expected)
        mm = fit(ft, tr, y)
        bank.append(mm)
        idx = ft["raw"][ix]
        assert np.array_equal(ft["owners"][idx], ix)
        votes = one_vote(mm, ft["word"][idx], ft["meter"][idx], ft["lay_raw"][ix])
        parts.append(gather(votes, ss, bs, margins[idx]))
        order.append(ix)
        print(
            "Held fold", k, "training rows", len(tr), "held rows", len(ix), flush=True
        )
    ix = np.concatenate(order)
    assert np.array_equal(np.sort(ix), ft["owners"])
    models = judge(np.vstack(parts), ix, np.array([], int), g, l, y)
    with output.open("xb") as stream:
        joblib.dump((bank, models), stream, compress=1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("train4", type=Path)
    parser.add_argument("train14", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.training, [args.train4, args.train14], args.output)
