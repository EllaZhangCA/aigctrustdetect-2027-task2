"""Fit the fold-specific margin screens and direction-specific policy heads."""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def fit_policy(labels, groups, languages, length, folds, raw, cal, scores):
    """Scores are OOF columns general 4B, general 14B, Arabic 4B, Arabic 14B."""
    y, g, lang_id, f = map(np.asarray, (labels, groups, languages, folds))
    n = len(y)
    d = {"length": np.asarray(length)}
    if any(z.shape != (n,) for z in (y, g, lang_id, f, d["length"])):
        raise ValueError("unaligned columns")
    if len(set(zip(g, f))) != len(set(g)) or set(f) != set(range(5)):
        raise ValueError("expected five source-disjoint folds")
    if raw.shape != cal.shape or raw.shape != (n, 5) or scores.shape != (n, 4):
        raise ValueError("expected two state matrices and one score matrix")
    if (
        not np.isfinite(scores).all()
        or not np.isin(y, [0, 1]).all()
        or not np.isin(lang_id, range(4)).all()
    ):
        raise ValueError("invalid labels, languages or scores")
    if not (scores[lang_id != 1, 2:] == 0).all():
        raise ValueError("Arabic channels must be zero outside Arabic")

    def features(ix, st, s, variant, view, target):
        # All quantities available for a single inference. Cache key dispatches only the same-text scores.
        sign = 2 * target - 1
        q4, q14 = [sign * s["general", k, "score"][ix] for k in (4, 14)]
        field = view if view in ("phrase", "width") and variant == "word" else "score"
        if variant == "none":
            a4 = a14 = np.zeros(len(ix))
        else:
            a4, a14 = [sign * s[variant, k, field][ix] for k in (4, 14)]
        bad = (st[:, 3] != 0) | (st[:, 4] != 0)
        q = np.minimum(q4, q14)
        x = np.column_stack(
            [
                q4,
                q14,
                q,
                abs(q4 - q14),
                np.log1p(d["length"][ix]),
                np.eye(4)[lang_id[ix]],
                st[:, 0] != st[:, 2],
                st[:, 1] != st[:, 2],
                st[:, 3] != 0,
                st[:, 4] != 0,
                q * bad,
                a4,
                a14,
                np.minimum(a4, a14),
            ]
        )
        assert np.isfinite(x).all()
        return x, q > 0, np.column_stack([a4, a14])

    def fit(parts, variant, t):
        xs = []
        ids = []
        for tr, views, s in parts:
            for view, st in views.items():
                x, same, _ = features(tr, st, s, variant, view, t)
                j = same & (st[:, 2] != t)
                xs.append(x[j])
                ids.append(tr[j])
        j = np.concatenate(ids)
        x = np.vstack(xs)
        gold = (y[j] == t).astype(int)
        w = 1 / np.bincount(j, minlength=n)[j]
        counts = [len(set(g[j[gold == k]])) for k in range(2)]
        m = None
        if min(counts) >= 3:
            m = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.5, solver="lbfgs", max_iter=500, tol=1e-8),
            )
            m.fit(
                x,
                gold,
                standardscaler__sample_weight=w,
                logisticregression__sample_weight=w,
            )
            assert m[-1].n_iter_[0] < 500
        return m, dict(
            cases=len(j),
            documents=len(set(j)),
            sources=len(set(g[j])),
            harm_sources=counts[0],
            fix_sources=counts[1],
            trained=m is not None,
        )

    states = {"raw": raw, "cal": cal}
    s = {
        (kind, k, "score"): scores[:, 2 * j + m]
        for j, kind in enumerate(("general", "word"))
        for m, k in enumerate((4, 14))
    }
    parts = []
    cut = np.empty((2, 5, 4, 2))
    for b in range(5):
        ix = np.flatnonzero(f == b)
        for m, k in enumerate((4, 14)):
            u = s["general", k, "score"]
            for lang in range(4):
                for t in (0, 1):
                    a = ix[(lang_id[ix] == lang) & (y[ix] != t)]
                    v = np.sort((2 * t - 1) * u[a])
                    budget = (len(a) + 1) // 100
                    cut[m, b, lang, t] = max(0.0, v[-budget]) if budget else np.inf
        parts.append((ix, {name: u[ix] for name, u in states.items()}, s))
    judges = {t: fit(parts, "word", t)[0] for t in (0, 1)}
    return cut, judges
