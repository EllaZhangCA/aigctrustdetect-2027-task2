"""Fit the two Chinese review layers from source-held-out development margins."""
import argparse
import csv
import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, solver='lbfgs', max_iter=500, tol=1e-08))


def fit_logit(x, y1, w):
    m = logistic().fit(x, y1, standardscaler__sample_weight=w, logisticregression__sample_weight=w)
    assert m[-1].n_iter_[0] < 500
    return m


def qrows(q, ix, v):
    return np.column_stack([q[k, n, v if k == 'word' and v in ('phrase', 'width') else 'score'][ix] for k in ('general', 'word') for n in (4, 14)])


def joint_vector(base, ss, qs, bs):
    sign = (1 - 2 * base.astype(int))[:, None]
    pairs = np.column_stack([ss[:, :2], bs[:, :2], qs[:, :2]]) * sign
    old, lin, raw, svm, q4, q14 = pairs.T
    return np.column_stack([pairs, np.minimum(q4, q14), np.minimum(old, raw), np.maximum(old, raw), np.abs(raw - old), np.abs(q14 - q4), old > 0, (old > 0) * lin, (raw > 0) * svm])


def fit_first(parts, sp, body, ev, y, g, l):
    X = []
    ids = []
    goals = []
    blocks = []
    for k, ((tr, views, q), z, bodyrow) in enumerate(zip(parts, sp, body)):
        for view, st in views.items():
            base = st[:, 2]
            ss = z[view][tr]
            qs = qrows(q, tr, view)
            bs = bodyrow['raw'][tr]
            x = joint_vector(base, ss, qs, bs)
            use = (l[tr] == 2) & ((x[:, 0] > 0) ^ (x[:, 2] > 0))
            X.append(x[use])
            ids.append(tr[use])
            goals.append(1 - base[use])
            blocks.append(np.full(use.sum(), k))
    x = np.vstack(X)
    ii = np.concatenate(ids)
    t = np.concatenate(goals)
    kk = np.concatenate(blocks)
    assert set(g[ii]).isdisjoint(g[ev])
    target = (y[ii] == t).astype(int)
    w = 1.0 / np.bincount(ii, minlength=len(y))[ii]
    models = {}
    stats = []
    for goal in (0, 1):
        for skip in [-1] + list(range(len(parts))):
            q = (kk != skip) & (t == goal)
            z = [len(set(g[ii[q & (target == h)]])) for h in [0, 1]]
            models[goal, skip] = fit_logit(x[q], target[q], w[q]) if min(z) >= 5 else None
            stats.append(dict(goal=goal, skip=skip, n=int(q.sum()), sources=len(set(g[ii[q]])), fix=z[1], harm=z[0], trained=min(z) >= 5))
    return (models, stats)


COLS = {'second': [0, 1, 2, 3, 7, 8, 9, 11, 12, 13], 'no_body_strength': [0, 1, 11, 12], 'no_norm_strength': [2, 3, 11, 13]}


def fit_roles(parts, sp, body, ev, y, g, l):
    std, _ = fit_first(parts, sp, body, ev, y, g, l)
    X = []
    ids = []
    goals = []
    blocks = []
    for k, ((tr, views, q), z, bod) in enumerate(zip(parts, sp, body)):
        assert set(g[tr]).isdisjoint(g[ev])
        for view, st in views.items():
            base = st[:, 2]
            x = joint_vector(base, z[view][tr], qrows(q, tr, view), bod['raw'][tr])
            lone = (l[tr] == 2) & ((x[:, 0] > 0) ^ (x[:, 2] > 0))
            X.append(x[lone])
            ids.append(tr[lone])
            goals.append(1 - base[lone])
            blocks.append(np.full(lone.sum(), k))
    x = np.vstack(X)
    ii = np.concatenate(ids)
    t = np.concatenate(goals)
    kk = np.concatenate(blocks)
    target = (y[ii] == t).astype(int)
    w = 1.0 / np.bincount(ii, minlength=len(y))[ii]
    assert np.isfinite(x).all() and set(g[ii]).isdisjoint(g[ev])
    skiplist = [-1] + list(range(len(parts)))
    models = {}
    profiles = {}
    report = []
    for goal in [0, 1]:
        for skip in skiplist:
            sel = (t == goal) & (kk != skip)
            if std[goal, skip] is not None:
                for code, c in COLS.items():
                    models[goal, skip, code] = fit_logit(x[sel][:, c], target[sel], w[sel])
        for prop in [0, 1]:
            event = (t == goal) & (x[:, 11] == prop)
            right = True
            for skip in skiplist:
                take = event & (kk != skip)
                loss = set(g[ii[take & (target == 0)]])
                clean = set(g[ii[take & (target == 1)]]) - loss
                ok = len(clean) >= 5 and len(clean) > len(loss)
                right = right and ok
                if skip == -1:
                    val = np.array([x[take & (g[ii] == h), 4:6].mean(0) for h in sorted(clean)]).reshape(-1, 2)
                    tail = np.sort(val, axis=0)
                report.append(dict(goal=goal, norm=prop, skip=skip, n=int(take.sum()), good=len(clean), bad=len(loss), eligible=ok, judge=std[goal, skip] is not None))
            profiles[goal, prop] = (right, tail)
    return ((std, models, profiles), report)


FEATURES = {'main': list(range(6)), 'uniform': list(range(6)), 'no_q_score': [0, 1, 2, 3], 'no_body_score': [0, 1, 4, 5]}


def human_vector(ss, bs, qs):
    return -np.concatenate([ss[..., :2], bs[..., :2], qs[..., :2]], axis=-1)


def weights(x, truth, groups, hard):
    result = np.zeros(len(truth))
    power = (x > 0).sum(1)
    for k in np.unique(groups):
        i = np.flatnonzero(groups == k)
        h = i[truth[i] == 1]
        m = i[truth[i] == 0]
        assert len(h) and len(m)
        result[h] = 1.0 / len(h)
        result[m] = (0.5 if hard else 1.0) / len(m)
        top = m[power[m] == power[m].max()]
        if hard:
            result[top] += 0.5 / len(top)
    return result


def fit_pooled(parts, sp, body, ev, y, g, l):
    X = []
    ids = []
    blocks = []
    for k, ((tr, views, q), z, bod) in enumerate(zip(parts, sp, body)):
        assert not set(g[tr]) & set(g[ev])
        ix = tr[l[tr] == 2]
        X.append(human_vector(z['raw'][ix], bod['raw'][ix], qrows(q, ix, 'raw')))
        ids.append(ix)
        blocks.append(np.full(len(ix), k))
    x = np.vstack(X)
    ii = np.concatenate(ids)
    block = np.concatenate(blocks)
    assert len(set(ii)) == len(ii) and np.isfinite(x).all()
    groups = g[ii]
    truth = (y[ii] == 0).astype(int)
    assert len(set(zip(groups, block))) == len(set(groups))
    bucket = np.array([int.from_bytes(hashlib.sha256(('review36/' + str(int(h))).encode()).digest()[:4], 'little') % 5 for h in groups])
    models = {}
    logs = []
    for key, cols in FEATURES.items():
        w = weights(x[:, cols], truth, groups, key != 'uniform')
        assert np.isclose(w.sum(), 2 * len(set(groups)))
        drop = [np.ones(len(x), bool)] + [bucket != i for i in range(5)]
        if key == 'main':
            drop.extend((block != i for i in range(len(parts))))
        for i, keep in enumerate(drop):
            count = len(set(groups[keep]))
            assert not set(groups[keep]) & set(groups[~keep])
            m = fit_logit(x[keep][:, cols], truth[keep], w[keep]) if count >= 5 else None
            models[key, i] = m
            logs.append(dict(model=key, fit=i, sources=count, held=len(set(groups[~keep])), trained=m is not None))
    return (models, logs)


def prepare(meta, panel):
    """Keep only the Chinese rows, in their original order inside each fold."""
    if meta.shape != (21600,) or meta.dtype.names != ("group", "fold", "lang", "y"):
        raise ValueError("Expected the development metadata with four integer columns")
    ix = np.flatnonzero(meta["lang"] == 2)
    if ix.shape != (5400,) or panel["ix"].dtype.kind not in "iu" or not np.array_equal(panel["ix"], ix):
        raise ValueError("Expected ordered, zero-based Chinese development row indices")
    y, g, fold, lang = (meta[c][ix] for c in ("y", "group", "fold", "lang"))
    if set(fold) != set(range(5)) or set(y) != {0, 1} or len(set(g)) != 900:
        raise ValueError("Invalid Chinese fold, label or group counts")
    if len(set(zip(meta["group"], meta["fold"]))) != len(set(meta["group"])):
        raise ValueError("A development source spans folds")
    if set(g[y == 0]) != set(g[y == 1]) or (y == 0).sum() != 900:
        raise ValueError("Expected a human and generated examples in each group")
    arrays = {}
    for key, width in (("raw", 5), ("cal", 5), ("specialist", 2), ("body", 2), ("neural", 2)):
        a = panel[key]
        if a.shape != (len(ix), width) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"Expected finite {key} with shape ({len(ix)}, {width})")
        if key in ("raw", "cal") and not np.isin(a[:, 2], [0, 1]).all():
            raise ValueError(f"Expected binary decisions in {key} column 2")
        arrays[key] = a
    states = {}
    for j, size in enumerate((4, 14)):
        states["general", size, "score"] = arrays["neural"][:, j].astype(float)
        states["word", size, "score"] = np.zeros(len(y))
    parts, sp, body = [], [], []
    for k in range(5):
        rows = np.flatnonzero(fold == k)
        views = {v: arrays[v][rows] for v in ("raw", "cal")}
        parts.append((rows, views, states))
        sp.append(dict.fromkeys(views, arrays["specialist"].astype(float)))
        body.append({"raw": arrays["body"].astype(float)})
    return parts, sp, body, np.array([], int), y, g, lang


def fit(meta, panel, directory):
    args = prepare(meta, panel)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, fitter in (("judges35", fit_roles), ("judges36", fit_pooled)):
        pack, logs = fitter(*args)
        joblib.dump(pack, directory / (name + ".joblib"))
        with (directory / (name + ".csv")).open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(logs[0]))
            writer.writeheader()
            writer.writerows(logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("development.csv"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("fitted_chinese"))
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args()
    meta = np.genfromtxt(options.metadata, names=True, delimiter=",", dtype=np.int64)
    with np.load(options.features, allow_pickle=False) as panel:
        if options.check_only:
            prepare(meta, panel)
            print("Chinese development panel passed structural checks.")
        else:
            fit(meta, panel, options.output)


if __name__ == "__main__":
    main()
