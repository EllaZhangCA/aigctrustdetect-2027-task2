"""Training for normalized and alphabetic reviewers and their directional approvals."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unicodedata as ud

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training_first")]

import joblib
import numpy as np
from scipy.special import expit
from lightgbm import LGBMClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.svm import LinearSVC

from passage import stats, boundary, encode, packed, concat, estimates, route
from review import norm, feat, lay, pure
from training_evidence import passages
from fit_first import Boost, held_scores, fit_vocab
from refit import reflow, margins


def warp(s, r, widths, punct=False, deco=False):
    u = norm(s, r)
    pos = 0
    lines = []
    while pos < len(u):
        k = len(lines)
        size = widths[k % len(widths)]
        end = min(len(u), pos + size)
        if end < len(u):
            if punct:
                near = [
                    z
                    for z in range(max(pos + 9, end - 17), min(len(u), end + 18))
                    if ud.category(u[z - 1]).startswith("P") and (r == 2 or u[z] == " ")
                ]
                if near:
                    end = min(near, key=lambda z: abs(z - end))
            if r != 2:
                j0 = u.find(" ", end)
                end = len(u) if j0 < 0 else j0
        lines.append(u[pos:end])
        pos = end + int(r != 2)
    return ("\n  " if deco else "\n").join(lines)


def logistic():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, solver="lbfgs", max_iter=500, tol=1e-8),
    )


def augment33(t, rng):
    # Training-only sentence breaks, favouring final punctuation, with a random budget per document.
    u = norm(t, 2)
    limit = int(rng.integers(38, 130))
    punct = "！？。" if rng.random() < 0.5 else "；？！。，、："
    ends = [i + 1 for i, c in enumerate(u) if c in punct]
    rows = []
    a = 0
    period = int(rng.integers(2, 8))
    while a < len(u):
        h = int(rng.uniform(0.72, 1.13) * limit)
        opts = [j for j in ends if a + 12 <= j <= a + h]
        e = max(opts) if opts else min(len(u), a + h)
        rows.append(u[a:e])
        a = e
    sep = rng.choice(["", "\n", "  "])
    return "\n".join(
        (sep if j and j % period == 0 else "") + v for j, v in enumerate(rows)
    )


def encoder():
    return make_pipeline(
        HashingVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            n_features=2**18,
            lowercase=False,
            alternate_sign=False,
            norm=None,
        ),
        TfidfTransformer(sublinear_tf=True),
        LinearSVC(
            dual=True,
            C=1.0,
            class_weight="balanced",
            random_state=332412,
            max_iter=3000,
        ),
    )


def train_layout(x0, x1, x2):
    n = len(x0)
    m = LGBMClassifier(
        n_jobs=1,
        n_estimators=80,
        num_leaves=9,
        learning_rate=0.10,
        reg_lambda=2,
        deterministic=True,
        force_col_wise=True,
        random_state=332424,
        verbosity=-1,
    )
    return m.fit(
        np.vstack([x0, x1, x2]),
        np.repeat([0, 1, 1], n),
        sample_weight=np.repeat([1.0, 0.5, 0.5], n),
    ).booster_


def trainpair(obj, tr, ev, base, r, rows, edge, x0):
    u = [base[i] for i in tr]
    lin = encoder().fit(u, obj.y[tr])
    linear = lin.decision_function([base[i] for i in ev])
    if r == 1:
        return (lin,), linear[:, None]
    voc = fit_vocab(rows[k] for k in tr)
    table, lm, _ = held_scores(obj, tr, obj.fold, base)

    def features(ids, le):
        return np.column_stack(
            [
                le,
                concat(encode([rows[k] for k in ids], voc)[0]),
                np.stack([edge[k] for k in ids]),
            ]
        )

    tree = Boost(features(tr, lm[tr]), obj.y[tr]).model
    p = tree.predict(
        features(ev, estimates(table, packed(base[i] for i in ev))),
        raw_score=True,
        num_threads=1,
    )
    fmt = train_layout(x0["raw"][tr], x0["train1"][tr], x0["train2"][tr])
    return (voc, table, tree, lin, fmt), np.column_stack((p, linear))


def prepare(obj, r, idx):
    text = {i: norm(obj.text[i], r) for i in idx}
    rows = {i: stats(text[i], r) for i in idx}
    edges = {i: boundary(text[i], r) for i in idx}
    rng = np.random.default_rng(242411 + r)
    aug = {}
    base = {}
    for i in idx:
        u = text[i]
        w = int(rng.integers(24, 96))
        v = warp(
            u,
            r,
            [w] if rng.random() < 0.5 else list(rng.integers(20, 96, 5)),
            deco=rng.random() < 0.3,
        )
        if u != v:
            aug[i] = lay(v)
        base[i] = lay(obj.text[i])
    q = {i: pure(obj.text[i], r) for i in idx}
    a = e = fmt = None
    if r == 2:
        a = {i: stats(q[i], 2) for i in idx}
        e = {i: boundary(q[i], 2) for i in idx}
        rng = np.random.default_rng(333316)
        fmt = {}
        for v in ["raw", "train1", "train2"]:
            m = np.zeros((len(obj.y), len(feat("一"))), np.float32)
            for i in idx:
                s = obj.text[i]
                if v == "train1":
                    s = augment33(s, rng)
                if v == "train2":
                    s = warp(
                        s,
                        r,
                        list(rng.integers(25, 90, size=6)),
                        deco=rng.random() < 0.3,
                    )
                m[i] = feat(s)
            fmt[v] = m
    return text, rows, edges, aug, base, q, a, e, fmt


def fit_pair(obj, tr, ev, r, data):
    text, rows, edges, aug, base, q, a, e, fmt = data
    voc = fit_vocab(rows[i] for i in tr)
    table, lm, _ = held_scores(obj, tr, obj.fold, text)

    def fx(ids, ls):
        return np.column_stack(
            [
                ls,
                concat(encode([rows[k] for k in ids], voc)[0]),
                np.stack([edges[k] for k in ids]),
            ]
        )

    tree = Boost(fx(tr, lm[tr]), obj.y[tr]).model
    lin = logistic().fit(
        lm[tr],
        obj.y[tr],
        logisticregression__sample_weight=np.where(obj.y[tr] == 0, 3.0, 0.6),
    )
    extra = np.stack([aug[i] for i in tr if i in aug])
    fm = (
        LGBMClassifier(
            n_jobs=1,
            n_estimators=60,
            num_leaves=9,
            learning_rate=0.1,
            reg_lambda=2,
            deterministic=True,
            force_col_wise=True,
            random_state=241224,
            verbosity=-1,
        )
        .fit(
            np.vstack([np.stack([base[i] for i in tr]), extra]),
            np.r_[np.zeros(len(tr)), np.ones(len(extra))],
        )
        .booster_
    )
    model = voc, table, tree, lin, fm
    be, bs = trainpair(obj, tr, ev, q, r, a, e, fmt)
    le = estimates(table, packed(text[i] for i in ev))
    raw = np.column_stack(
        (
            tree.predict(fx(ev, le), raw_score=True, num_threads=1),
            lin.decision_function(le),
            fm.predict(np.stack([base[i] for i in ev]), num_threads=1),
        )
    )
    cal = raw.copy()
    cal[:, 2] = fm.predict(
        np.stack([lay(reflow(obj.text[i], r)) for i in ev]), num_threads=1
    )
    if r == 2:
        bs = np.column_stack(
            (
                bs,
                be[-1].predict(fmt["raw"][ev], num_threads=1),
                [sum(bool(t.strip()) for t in obj.text[i].splitlines()) for i in ev],
            )
        )
    return (model, be), raw, cal, bs


def features(st, lang, length, spec, q):
    target = 1 - st[:, 2]
    sign = 2 * target - 1
    margin, character, layout = spec.T
    margin = margin * sign
    character = character * sign
    g4, g14, a4, a14 = (q * sign[:, None]).T
    bad = (st[:, 3] != 0) | (st[:, 4] != 0)
    x = np.column_stack(
        [
            target,
            lang == 1,
            np.log1p(length),
            bad,
            st[:, 3] != 0,
            st[:, 4] != 0,
            st[:, 0] != st[:, 2],
            st[:, 1] != st[:, 2],
            margin,
            character,
            layout,
            g4,
            g14,
            a4,
            a14,
            np.minimum(g4, g14),
            np.minimum(a4, a14),
            abs(g4 - g14),
            margin * bad,
            margin * layout,
            layout * target,
            layout * (lang == 1),
            np.minimum(g4, g14) * bad,
        ]
    )
    assert np.isfinite(x).all()
    return x, margin


def fit_logit(x, y1, w):
    m = logistic().fit(
        x, y1, standardscaler__sample_weight=w, logisticregression__sample_weight=w
    )
    assert m[-1].n_iter_[0] < 500
    return m


def calibration_block(ids):
    return np.array(
        [
            int(hashlib.sha256(("risk31." + str(int(i))).encode()).hexdigest(), 16) % 4
            for i in ids
        ]
    )


def ar_features(q, sp, body):
    return np.column_stack([q, sp[:, :2], body[:, 0]])


def balanced(x, yy):
    w = len(yy) / (2 * np.bincount(yy)[yy])
    assert len(np.unique(yy)) == 2
    return fit_logit(x, yy, w)


def fit_decision(obj, states, scores, sp, body):
    """One held-out prediction per development passage per view."""
    y, g, lang = obj.y, obj.group, obj.routes
    d = {
        "fold": obj.fold,
        "length": np.array([len("".join(t.split())) for t in obj.text]),
    }
    if scores.shape != (len(y), 4) or not np.isfinite(scores).all():
        raise ValueError("Expected four finite margin columns")
    for key in ["raw", "cal"]:
        if (
            states[key].shape != (len(y), 5)
            or not np.isin(states[key][:, 2], [0, 1]).all()
        ):
            raise ValueError("Expected aligned first-stage states")
    parts = []
    for held in range(5):
        ix = np.flatnonzero(obj.fold == held)
        parts.append((ix, {k: states[k][ix] for k in ("raw", "cal")}, scores))

    def train(s, o, parts, spec):
        X = []
        Y = []
        ids = []
        for (tr, views, q), z in zip(parts, spec):
            for v, st in views.items():
                x, m = features(st, lang[tr], d["length"][tr], z[v][tr], q[tr])
                sel = np.isin(lang[tr], [1, 2]) & (m > 0)
                X.append(x[sel])
                Y.append((y[tr] != st[:, 2])[sel].astype(int))
                ids.append(tr[sel])
        ix = np.concatenate(ids)
        x = np.vstack(X)
        target = np.concatenate(Y)
        assert np.all(d[s][ix] != o) and set(g[ix]).isdisjoint(g[d[s] == o])
        w = 1 / np.bincount(ix, minlength=len(y))[ix]
        counts = [len(set(g[ix[target == k]])) for k in (0, 1)]
        m = None
        if min(counts) >= 3:
            m = logistic().fit(
                x,
                target,
                standardscaler__sample_weight=w,
                logisticregression__sample_weight=w,
            )
            assert m[-1].n_iter_[0] < 500
        info = dict(
            scheme=s,
            outer=o,
            n=len(ix),
            documents=len(set(ix)),
            sources=len(set(g[ix])),
            harm_sources=counts[0],
            fix_sources=counts[1],
            fit=int(m is not None),
        )
        return m, info

    def build_meta(parts, sp, body, ev):
        zx = []
        zi = []
        ax = []
        ai = []
        rank = []
        for (tr, _, q), z, bod in zip(parts, sp, body):
            assert not set(g[tr]) & set(g[ev])
            ii = tr[lang[tr] == 2]
            zx.append(bod["raw"][ii, :2])
            zi.append(ii)
            jj = tr[lang[tr] == 1]
            x = ar_features(q[jj], z["raw"][jj], bod["raw"][jj])
            ax.append(x)
            ai.append(jj)
            block = calibration_block(g[jj])
            logit = np.full(len(jj), np.nan)
            for k in range(4):
                train = block != k
                held = ~train
                assert not set(g[jj[train]]) & set(g[jj[held]])
                if held.any():
                    logit[held] = balanced(x[train], y[jj[train]]).decision_function(
                        x[held]
                    )
            assert np.isfinite(logit).all()
            rank.append(logit)
        zi = np.concatenate(zi)
        ai = np.concatenate(ai)
        assert len(set(zi)) == len(zi) and len(set(ai)) == len(ai)
        zh = balanced(np.vstack(zx), y[zi])
        arab = balanced(np.vstack(ax), y[ai])
        null = {
            t: np.sort(expit((2 * t - 1) * np.concatenate(rank)[y[ai] != t]))
            for t in (0, 1)
        }
        stats = dict(
            zh_n=len(zi),
            ar_n=len(ai),
            zh_sources=len(set(g[zi])),
            ar_sources=len(set(g[ai])),
            null_H=len(null[1]),
            null_M=len(null[0]),
            zh_w_tree=zh[-1].coef_[0, 0],
            zh_w_linear=zh[-1].coef_[0, 1],
        )
        return (zh, arab, null), stats

    judge, approval = train("fold", 5, parts, sp)
    meta, details = build_meta(parts, sp, body, np.array([], int))
    if judge is None or not all(len(v) for v in meta[2].values()):
        raise ValueError("Insufficient approval data")
    return (judge, meta), approval, details


def fit_committees(obj, directory):
    """Fit five members for each specialist language. Write each model once."""
    n = len(obj.y)
    sp = [{view: np.zeros((n, 3)) for view in ("raw", "cal")} for _ in range(5)]
    body = [{"raw": np.zeros((n, 4))} for _ in range(5)]
    for r in (1, 2):
        idx = np.flatnonzero(obj.routes == r)
        data = prepare(obj, r, idx)
        for k in range(5):
            tr = idx[obj.fold[idx] != k]
            ev = idx[obj.fold[idx] == k]
            assert set(obj.group[tr]).isdisjoint(obj.group[ev])
            model, raw, cal, bs = fit_pair(obj, tr, ev, r, data)
            with (directory / f"committee{r}_{k}.joblib").open("xb") as out:
                joblib.dump(model, out, compress=3, protocol=5)
            sp[k]["raw"][ev] = raw
            sp[k]["cal"][ev] = cal
            body[k]["raw"][ev, : bs.shape[1]] = bs
            print("language", r, "held fold", k, "observations", len(ev), flush=True)
    return sp, body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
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
    assert set(b) == set(range(5)) and set(r) == set(range(4))
    obj = SimpleNamespace(text=text, y=y, group=g, routes=r, fold=b)
    scores = margins(obj, args.scores)
    with np.load(args.scores / "v23.npz", allow_pickle=False) as z:
        states = {key: z[key] for key in ("raw", "cal")}
    args.out.mkdir(parents=True, exist_ok=False)
    sp, body = fit_committees(obj, args.out)
    model, approval, details = fit_decision(obj, states, scores, sp, body)
    with (args.out / "decision.joblib").open("xb") as out:
        joblib.dump(model, out)
    print(approval, details)


if __name__ == "__main__":
    main()
