"""Five-fold residual readouts and logistic calibration for StateReview."""
import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
from scipy.linalg import solve
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FOLDS = range(5)
GENERAL = ("general4", "general14")
ARABIC = GENERAL + ("word4", "word14")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def views(bits):
    """Decode BF16 bit patterns and summarize the twelve residual positions."""
    require(bits.dtype == np.uint16 and bits.ndim == 3 and bits.shape[1] == 12,
            "Expected uint16 BF16 bits with shape (documents, 12, width)")
    x = (bits.astype(np.uint32) << 16).view(np.float32)
    require(np.isfinite(x).all(), "Nonfinite activations")
    x = unit(x)
    level = np.concatenate([unit(x.mean(1)), x[:, -1]], axis=1)
    delta = x[:, 6:].mean(1) - x[:, :6].mean(1)
    step = np.abs(np.diff(x, axis=1)).mean(1)
    motion = np.concatenate([unit(delta), unit(step), unit(x.std(1))], axis=1)
    return level, motion


def ridge(kernel, train, held, y):
    """Class-weighted dual ridge with an unpenalized intercept."""
    gram = kernel[np.ix_(train, train)]
    target = 2.0 * y[train].astype(float) - 1.0
    weights = np.where(target > 0, 0.6, 3.0)
    penalty = 0.5 * (gram.diagonal().mean() - gram.mean())
    require(penalty > 0, "Degenerate training features")
    gram.flat[::len(train) + 1] += penalty / weights
    rhs = np.column_stack([target, np.ones(len(train))])
    sol = solve(gram, rhs, assume_a="pos", check_finite=False)
    bias = sol[:, 0].sum() / sol[:, 1].sum()
    beta = sol[:, 0] - bias * sol[:, 1]
    require(abs(beta.sum()) < 1e-5, "Invalid ridge intercept")
    return kernel[np.ix_(held, train)] @ beta + bias, beta, bias


def check_partition(fold, group):
    require(fold.ndim == 1 and group.shape == fold.shape, "Invalid source metadata")
    require(fold.dtype.kind in "iu" and group.dtype.kind in "iu" and (group >= 0).all(),
            "Source and fold indices must be nonnegative integers")
    require(set(fold) == set(FOLDS), "Expected fold numbers 0 through 4")
    for k in FOLDS:
        if np.intersect1d(group[fold == k], group[fold != k]).size:
            raise ValueError("Source spans multiple folds")


def assemble_margins(directory, script, lang, fold, adapters=None):
    """Collect each document's margin from the model that excluded its fold."""
    ids = np.flatnonzero(lang == script)
    names = ARABIC if script == 1 else GENERAL
    matrix = np.full((len(ids), len(names)), np.nan)
    for j, name in enumerate(names):
        folder = adapters[int(name.endswith("14"))] if adapters else directory
        scope = lang == 1 if name.startswith("word") else np.ones(len(lang), dtype=bool)
        for k in FOLDS:
            rows = np.flatnonzero(fold[ids] == k)
            with np.load(folder / f"{name}_fold5{k}.npz", allow_pickle=False) as part:
                train, ix, score = part["train"], part["ix"], part["score"]
                np.testing.assert_array_equal(train, np.flatnonzero(scope & (fold != k)))
                np.testing.assert_array_equal(ix, np.flatnonzero(scope & (fold == k)))
                require(score.shape == ix.shape, "Invalid margin shape")
                loc = np.searchsorted(ix, ids[rows])
                np.testing.assert_array_equal(ix[loc], ids[rows])
                matrix[rows, j] = score[loc]
    require(np.isfinite(matrix).all(), "Missing or nonfinite out-of-fold margin")
    return matrix


def fit_route(y, group, fold, prior, margins, channels):
    """Fit one script. channels yields one aligned array per neural input."""
    check_partition(fold, group)
    n = len(fold)
    require(y.shape == prior.shape == (n,) and set(y) == {0, 1} and
            np.isin(prior, [0, 1]).all(), "Invalid targets or upstream predictions")
    require(margins.shape in ((n, 2), (n, 4)) and np.isfinite(margins).all(),
            "Expected two or four margin columns")
    blocks = [[], []]
    for batch in channels:
        require(len(batch) == n, "Feature rows do not match this script")
        for parts, x in zip(blocks, views(batch)):
            parts.append(x)
    require(len(blocks[0]) == margins.shape[1], "Channel count mismatch")
    held_scores = np.empty((n, 2))
    params = {}
    for view, parts in enumerate(blocks):
        kernel = np.zeros((n, n), dtype=np.float64)
        for part in parts:
            double = part.astype(np.float64)
            kernel += double @ double.T
            del double
        seen = np.zeros(n, dtype=int)
        for k in FOLDS:
            tr = np.flatnonzero(fold != k)
            ev = np.flatnonzero(fold == k)
            require(set(y[tr]) == {0, 1}, "One-class training fold")
            pred, beta, bias = ridge(kernel, tr, ev, y)
            weight = np.concatenate([p[tr].astype(float).T @ beta for p in parts])
            compiled = np.hstack([p[ev] for p in parts]) @ weight + bias
            np.testing.assert_allclose(pred, compiled, rtol=0, atol=1e-8)
            held_scores[ev, view] = pred
            params[f"w{k}_{view}"] = weight
            params[f"b{k}_{view}"] = bias
            seen[ev] += 1
        np.testing.assert_array_equal(seen, 1)
        del kernel
    design = np.column_stack([prior, margins, held_scores])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, tol=1e-8, max_iter=1000))
    model.fit(design, y)
    params["coef"] = model[-1].coef_[0] / model[0].scale_
    params["bias"] = model[-1].intercept_[0] - params["coef"] @ model[0].mean_
    probability = expit(design @ params["coef"] + params["bias"])
    np.testing.assert_allclose(probability, model.predict_proba(design)[:, 1], rtol=0, atol=1e-10)
    return params, held_scores


def train(args):
    columns = ("y", "lang", "fold", "group")
    if args.metadata.suffix.lower() == ".csv":
        data = np.genfromtxt(args.metadata, delimiter=",", names=True, dtype=np.int64, encoding="utf-8-sig")
        y, lang, fold, group = (data[key] for key in columns)
    else:
        with np.load(args.metadata, allow_pickle=False) as data:
            y, lang, fold, group = (data[key] for key in columns)
    check_partition(fold, group)
    require(y.shape == lang.shape == fold.shape == (21600,) and len(set(group)) == 3597,
            "Expected the development partition")
    require(np.isin(lang, range(4)).all(), "Invalid script")
    with np.load(args.margins / "v23.npz", allow_pickle=False) as prev:
        require(prev["raw"].shape == (len(y), 5), "Invalid first-stage panel")
        prior = prev["raw"][:, 2]
        require(np.isin(prior, (0, 1)).all(), "Expected binary first-stage predictions")
    word_rows = np.arange(5400)
    if args.mapping:
        with np.load(args.mapping, allow_pickle=False) as mapping:
            np.testing.assert_array_equal(mapping["idx"], np.flatnonzero(lang == 1))
            word_rows = mapping["raw"]
            require(word_rows.shape == (5400,) and word_rows.dtype.kind in "iu" and
                    (word_rows >= 0).all(), "Invalid Arabic activation row map")
    arrays = {}
    for name, folder in (("general", args.general), ("word", args.word)):
        for size, width in ((4, 2560), (14, 5120)):
            base = args.adapters[int(size == 14)] / name if args.adapters else folder
            require(base is not None, "Supply --adapters or both --general and --word")
            feature = np.load(base / f"features{size}.npy", mmap_mode="r", allow_pickle=False)
            require(feature.shape[1:] == (12, width) and feature.dtype == np.uint16,
                    "Invalid residual array")
            require(len(feature) == len(y) if name == "general" else word_rows.max() < len(feature),
                    "Activation row map out of range")
            if name == "word" and not args.mapping:
                require(len(feature) == len(word_rows), "Additional Arabic views require --mapping")
            arrays[name + str(size)] = feature
    if not args.check_only:
        require(args.output is not None, "Specify an unused output directory")
        args.output.mkdir(parents=True, exist_ok=False)
    for script in (0, 2, 3, 1):
        ids = np.flatnonzero(lang == script)
        require(len(ids) == 5400 and y[ids].sum() == 4500 and np.isin(y[ids], [0, 1]).all(),
                "Unexpected training counts")
        check_partition(fold[ids], group[ids])
        margins = assemble_margins(args.margins, script, lang, fold, args.adapters)
        print("Script", script, "rows", len(ids), "margin columns", margins.shape[1], flush=True)
        if args.check_only:
            continue
        names = ARABIC if script == 1 else GENERAL
        channels = (arrays[name][word_rows if name.startswith("word") else ids] for name in names)
        params, _ = fit_route(y[ids], group[ids], fold[ids], prior[ids], margins, channels)
        with (args.output / f"research_{script}.npz").open("xb") as f:
            np.savez(f, **params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("metadata", "margins"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--adapters", type=Path, nargs=2, metavar=("TRAIN4", "TRAIN14"))
    parser.add_argument("--general", type=Path)
    parser.add_argument("--word", type=Path)
    parser.add_argument("--mapping", type=Path, help="Arabic row map if alternate views are present")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    with threadpool_limits(limits=2):
        train(parser.parse_args())
