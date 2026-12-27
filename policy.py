"""Inference rules use only the current text, its branch outputs and frozen parameters."""

import numpy as np


def gate4(cut, st, l, q, k):
    t = 1 - int(st[2])
    sign = 2 * t - 1
    return bool((sign * q[:, 0] > cut[k, :, l, t]).all())


def features(st, l, length, s):
    t = 1 - int(st[2])
    sign = 2 * t - 1
    q4, q14, a4, a14 = [sign * z for z in s]
    bad = bool(st[3] or st[4])
    v = np.minimum(q4, q14)
    return np.column_stack(
        [
            q4,
            q14,
            v,
            abs(q4 - q14),
            np.repeat(np.log1p(length), 5),
            np.tile(np.eye(4)[l], (5, 1)),
            *[
                np.full(5, w)
                for w in (st[0] != st[2], st[1] != st[2], st[3] != 0, st[4] != 0)
            ],
            v * bad,
            a4,
            a14,
            np.minimum(a4, a14),
        ]
    )


def choose(model, st, l, length, u, v):
    base = int(st[2])
    t = 1 - base
    cut, judges = model
    if not gate4(cut, st, l, u, 0):
        return base
    assert v is not None
    if not gate4(cut, st, l, v, 1):
        return base
    s = [u[:, 0], v[:, 0], u[:, 1], v[:, 1]]
    if l == 1 and not all((2 * t - 1) * a.mean() > 0 for a in s[-2:]):
        return base
    if judges[t] is None:
        return base
    x = features(st, l, length, s)
    p = judges[t].predict_proba(x)[:, 1].mean()
    threshold = 0.5 if t else (0.6 if st[3] or st[4] else 0.9)
    return t if p >= threshold else base
