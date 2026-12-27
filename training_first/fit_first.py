"""Training core for the initial classifier. All data comes from the caller."""

from collections import Counter, defaultdict
import re
from types import SimpleNamespace
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import lightgbm as lgb
from lightgbm import LGBMClassifier
from passage import (
    BITS,
    BLOCKS,
    boundary,
    canonical,
    char_matrix,
    concat,
    encode,
    estimates,
    feature_key,
    lin_score,
    packed,
    route,
    stack,
    stats,
    structure,
    tfidf,
    transform,
    vector,
)

SEED = 271127
SEED2 = 20261216
VIEWS = ("space", "no_punct", "no_marks", "clean")
SLOTS = [
    "P6",
    "original",
    "two_LMs",
    "clean_lex",
    "raw_edge",
    "style_linear",
    "orthography",
    "coverage",
    "surprisal",
    "cadence",
    "subspace_A",
    "subspace_B",
]


class Boost:
    def __init__(self, x, y, prior=1.0):
        ds = lgb.Dataset(x, label=y, weight=prior * np.where(y == 0, 3.0, 0.6))
        self.model = lgb.train(
            dict(
                objective="binary",
                verbosity=-1,
                num_leaves=15,
                max_bin=63,
                min_data_in_leaf=15,
                seed=SEED,
                lambda_l2=2,
                num_threads=1,
                learning_rate=0.1,
                deterministic=True,
                force_col_wise=True,
            ),
            ds,
            num_boost_round=110,
        )

    def decision_function(self, x):
        return self.model.predict(x, raw_score=True, num_threads=1)


def weight(x):
    df = np.bincount(x.indices, minlength=x.shape[1])
    return ((1 + np.log((1 + x.shape[0]) / (1 + df))) * (df >= 3)).astype("f")


def fit_linear(x, y, pairs=None):
    # Common objective sum_g [CE(h) + mean_j CE(m_j) + lambda mean_j softplus(s_h - s_mj)].
    # L2 penalty 0.05||w||². Scale the unpenalized intercept to condition optimization.
    cost = np.where(y == 0, 1.0, 0.2)
    sign = 1 - 2 * y
    xt = x.T

    def fun(v):
        w = v[:-1].astype("f")
        s = x @ w + 0.05 * v[-1]
        r = sign * s
        val = cost @ np.logaddexp(0, r) + 0.05 * (w @ w)
        g = cost * sign * expit(r)
        if pairs is not None:
            h, m = pairs
            diff = s[h] - s[m]
            val += 0.2 * np.logaddexp(0, diff).sum()
            grad = 0.2 * expit(diff)
            np.add.at(g, h, grad)
            g[m] -= grad
        return val, np.r_[xt @ g.astype("f") + 0.1 * w, 0.05 * g.sum()]

    fit = minimize(
        fun,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 32, "maxcor": 5, "ftol": 1e-7},
    )
    if fit.status not in (0, 1):
        print("solver", fit.message)
    return fit.x[:-1].astype("f"), 0.05 * fit.x[-1]


def lin_fit(x, y):
    idf = weight(x)
    w, b = fit_linear(tfidf(x, idf), y)
    return idf, w, b


def clean_view(d, ix):
    return {i: transform(d.text[i], "clean") for i in ix}


def counts(p, y):
    h, start = p
    labels = np.repeat(y, np.diff(start))

    def hist(v, b):
        return np.bincount(v[v >= 0], minlength=1 << b).astype(np.int32)

    return [[hist(g[labels == a], b) for g, b in zip(h, BITS)] for a in (0, 1)]


def combine(collection):
    return [[sum(z) for z in zip(*lst)] for lst in zip(*collection)]


def held_scores(d, ix, inner, raw, extra=None):
    groups = {f: ix[inner[ix] == f] for f in np.unique(inner[ix])}
    queries = {f: packed(raw[i] for i in j) for f, j in groups.items()}
    bank = {f: counts(queries[f], d.y[j]) for f, j in groups.items()}
    out = np.full((len(d.y), 18 * len(BITS)), np.nan, np.float32)
    aug = out.copy()
    for f, j in groups.items():
        table = combine(v for k, v in bank.items() if k != f)
        out[j] = estimates(table, queries[f])
        if extra is not None:
            aug[j] = estimates(table, packed(extra[i] for i in j))
    return combine(bank.values()), out, aug


def fit_vocab(rows):
    total = defaultdict(Counter)
    for _, c in rows:
        for k, v in c.items():
            total[k].update(v.keys())
    limits = {"function": 64, "edge": 56, "marks": 18, "punct": 20, "rhythm": 48}
    return {
        k: [feature_key(k, item) for item, df in cn.most_common(limits[k]) if df >= 3]
        for k, cn in total.items()
    }


def make_x(ii, rows, vocab, lm, lin=None):
    x, _ = encode([rows[i] for i in ii], vocab)
    a = [lm[ii], concat(x)]
    if lin is not None:
        a.append(lin[ii])
    return np.column_stack(a)


def aug_texts(d, ix):
    # Uniform per source component. No inference-time randomization.
    keys = {
        g: VIEWS[int(np.random.default_rng([SEED, int(g)]).integers(4))]
        for g in np.unique(d.group[ix])
    }
    return {k: transform(d.text[k], keys[d.group[k]]) for k in ix}


def fit_aug(X, A, y):
    # Original:variant 3:1; identical total weight per source as for P5.
    return Boost(
        np.vstack((X, A)), np.tile(y, 2), prior=np.repeat([0.75, 0.25], len(y))
    )


def train_layout(x, y):
    z = lgb.Dataset(x, label=y)
    return lgb.train(
        dict(
            objective="multiclass",
            num_class=4,
            verbosity=-1,
            num_leaves=9,
            learning_rate=0.12,
            max_bin=63,
            min_data_in_leaf=20,
            lambda_l2=2,
            num_threads=1,
            deterministic=True,
            force_col_wise=True,
            seed=SEED2,
        ),
        z,
        num_boost_round=55,
    )


def flatten(t, lang_id):
    return "".join(t.split()) if lang_id == 2 else " ".join(t.split())


def mutations(t, lang_id, rng):
    yield t, 0
    # Either introduce a break inside a line or remove a randomly chosen break.
    cuts = [
        i
        for i, c in enumerate(t)
        if c == " "
        and 0 < i < len(t) - 1
        and not t[i - 1].isspace()
        and not t[i + 1].isspace()
    ]
    joins = [i for i, c in enumerate(t) if c == "\n"]
    if cuts or joins:
        make = not joins or (cuts and rng.random() < 0.5)
        s = int(rng.choice(cuts if make else joins))
        yield t[:s] + ("\n" if make else " ") + t[s + 1 :], 1
    base = flatten(t, lang_id)
    # Reflow on a different width range from the fixed validation transform.
    if rng.random() < 0.3 and t != base:
        other = base
    else:
        width = int(rng.choice([24, 31, 54, 79, 92]))
        if lang_id == 2:
            other = "\n".join(base[i : i + width] for i in range(0, len(base), width))
        else:
            rows = []
            current = []
            for word in base.split():
                current.append(word)
                if sum(map(len, current)) + len(current) - 1 >= width:
                    rows.append(" ".join(current))
                    current = []
            if current:
                rows.append(" ".join(current))
            other = "\n".join(rows)
    if other != t:
        yield other, 2
    noisy = t.replace(" ", str(rng.choice(["\t", "   ", "\u2002", "  "])))
    if rng.random() < 0.5:
        noisy = noisy.replace("\n", "\r\n")
    if t != noisy:
        yield noisy, 3


def blocks(style):
    counts = [72] + [style[k].shape[1] for k in BLOCKS] + [1, 72]
    starts = np.cumsum([0] + counts)
    names = ["raw", *BLOCKS, "linear", "clean"]
    return {name: np.arange(s, e) for name, s, e in zip(names, starts, starts[1:])}


def subspaces(ids):
    def cols(*keys):
        return np.concatenate([ids[k] for k in keys])

    allcols = cols(*ids)
    both = cols("raw", "clean").reshape(8, 18)
    v = [
        allcols,
        cols("raw", *BLOCKS, "linear"),
        cols("raw", "linear", "clean"),
        cols("clean", "core", "function", "edge"),
        cols("raw", "edge", "function", "core", "linear"),
        cols(*BLOCKS, "linear"),
        cols("raw", "format", "marks", "punct", "linear"),
        np.r_[both[:, 11:16].ravel(), cols("linear", "marks", "format", "core")],
        np.r_[
            both[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17]].ravel(),
            cols("linear", "function", "edge"),
        ],
        cols("rhythm", "core", "edge", "function", "raw", "clean", "linear"),
    ]
    for seed in range(2):
        rng = np.random.default_rng([SEED2, seed])
        v.append(
            np.unique(
                np.r_[
                    rng.choice(allcols, int(len(allcols) * 0.65), replace=False),
                    ids["linear"],
                ]
            )
        )
    assert len(v) == len(SLOTS)
    return v


def fit_one(z, y, groups, cols, k):
    # Subsample by whole connected component, coupled across both views.
    if k == 0:
        return fit_aug(z[0], z[1], y).model
    rng = np.random.default_rng([SEED2, 101, k])
    g = np.unique(groups)
    use = np.isin(groups, rng.choice(g, int(0.88 * len(g)), replace=False))
    a = z[0, use][:, cols]
    b = z[1, use][:, cols]
    yy = y[use]
    share = 0.0 if k == 1 else 0.25
    if share:
        a = np.vstack((a, b))
        w = np.repeat([1 - share, share], len(yy))
        yy = np.tile(yy, 2)
    else:
        w = 1.0
    train = lgb.Dataset(a, label=yy, weight=w * np.where(yy == 0, 3.0, 0.6))
    return lgb.train(
        dict(
            objective="binary",
            verbosity=-1,
            num_leaves=9,
            max_bin=47,
            min_data_in_leaf=14,
            seed=SEED2 + k,
            lambda_l2=1.5,
            num_threads=1,
            learning_rate=0.13,
            deterministic=True,
            feature_fraction=0.76,
            force_col_wise=True,
        ),
        train,
        num_boost_round=74,
    )


def mutate(t, rng):
    a = [m.start() for m in re.finditer(r"(?<=\S)(?=\S)", t)]
    b = [m.start() for m in re.finditer(r"(?<=\S) (?=\S)", t)]
    choices = a if a and (not b or rng.random() < 0.5) else b
    if not choices:
        return t
    n = min(len(choices), int(rng.integers(1, 4)))
    for j in sorted(rng.choice(choices, n, replace=False), reverse=True):
        t = t[:j] + "\n" + t[j + (t[j] == " ") :]
    return t


def learn(texts, script):
    rng = np.random.default_rng(231220 + script)
    x = []
    y = []
    rates = []
    for t in texts:
        a = canonical(t)
        b = mutate(a, rng)
        if a == b:
            continue
        x.extend([vector(a), vector(b)])
        y.extend([0, 1])
        rates.append((int(" " in a), a.count("\n"), b.count("\n")))
    model = LGBMClassifier(
        n_jobs=1,
        n_estimators=60,
        num_leaves=9,
        learning_rate=0.1,
        reg_lambda=2,
        deterministic=True,
        force_col_wise=True,
        random_state=231220,
        verbosity=-1,
    ).fit(np.stack(x), y)
    return model.booster_, np.array(rates)


def design(d):
    idx = np.arange(len(d.y))
    mat = char_matrix(d.text)
    rows = [stats(t, r) for t, r in zip(d.text, d.routes)]
    ts = aug_texts(d, idx)
    ar = [rows[i] if ts[i] == d.text[i] else stats(ts[i], d.routes[i]) for i in idx]
    mm = char_matrix(ts[i] for i in idx)
    return rows, mat, ts, ar, mm


def fit(d, tr, fold, rows, mat, ts, ar, mm, ref=None):
    train = lin_fit(mat[tr], d.y[tr]) if ref is None else ref["lin"]
    lin = np.full(len(d.y), np.nan)
    aux = lin.copy()
    for k in sorted(set(fold[tr])):
        i = tr[fold[tr] != k]
        j = tr[fold[tr] == k]
        assert not set(d.group[i]) & set(d.group[j])
        m = lin_fit(mat[i], d.y[i])
        lin[j] = lin_score(m, mat[j])
        aux[j] = lin_score(m, mm[j])
    clean = clean_view(d, tr)
    branches = {}
    for lang_id in range(4):
        i = tr[d.routes[tr] == lang_id]
        v = fit_vocab(rows[k] for k in i)
        raw, lm, aug = held_scores(d, i, fold, d.text, ts)
        nor, cl, _ = held_scores(d, i, fold, clean)
        x = stack(make_x(i, rows, v, lm, lin), cl[i])
        u = stack(make_x(i, ar, v, aug, aux), cl[i])
        p = fit_aug(x, u, d.y[i]).model
        if ref is not None:
            rv, raw, nor, old = ref["heads"][lang_id]
            assert rv == v and p.model_to_string() == old["P6"].model.model_to_string()
        r = fit_aug(
            stack(x, np.stack([boundary(d.text[j], lang_id) for j in i])),
            stack(u, np.stack([boundary(ts[j], lang_id) for j in i])),
            d.y[i],
        ).model
        st, _ = encode([rows[i[0]]], v)
        heads = [
            (cols, fit_one(np.stack([x, u]), d.y[i], d.group[i], cols, k))
            for k, cols in enumerate(subspaces(blocks(st)))
            if k
        ]
        rng = np.random.default_rng([SEED2, lang_id])
        ft = []
        lb = []
        for j in i:
            for t, status in mutations(d.text[j], lang_id, rng):
                ft.append(structure(t))
                lb.append(status)
        det = train_layout(np.stack(ft), np.array(lb))
        vet, _ = learn((d.text[j] for j in i), lang_id)
        branches[lang_id] = (v, raw, nor, p, r, heads, det, vet)
    return train, branches


def fit_first(text, labels, groups, folds, reference=None):
    """Fit one model from deduplicated training rows in their original order.

    Negative folds indicate groups added during the final full-data refit.
    The optional baseline must use the same feature-key representation.
    """
    y = np.asarray(labels, dtype=np.int32)
    group = np.asarray(groups)
    fold = np.asarray(folds).copy()
    if y.shape != group.shape or y.shape != fold.shape or y.shape != (len(text),):
        raise ValueError("unaligned input columns")
    if not np.isin(y, [0, 1]).all() or not np.isin(fold, [-1, 0, 1, 2, 3, 4]).all():
        raise ValueError("invalid labels or folds")
    if len(set(zip(group, fold))) != len(set(group)):
        raise ValueError("a related source spans multiple folds")
    d = SimpleNamespace(
        text=text, y=y, group=group, routes=np.array(list(map(route, text)))
    )
    for gr in np.unique(d.group[fold < 0]):
        fold[d.group == gr] = np.random.default_rng([SEED, int(gr)]).integers(5)
    return fit(d, np.arange(len(y)), fold, *design(d), ref=reference)
