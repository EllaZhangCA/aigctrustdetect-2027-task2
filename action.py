"""Score a passage from its adapter margins and pre-MLP BF16 states."""

import numpy as np
from pathlib import Path
from scipy.special import expit


def feature(slots, size):
    if slots.dtype != np.uint16 or slots.shape != (12, size):
        raise ValueError("BF16 slots")
    x = (slots.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite states")

    def unit(a):
        return a / np.maximum(1.0e-6, np.linalg.norm(a, axis=-1, keepdims=True))

    x = unit(x)
    return np.r_[unit(x.mean(0)), x[-1]], np.r_[
        unit(x[6:].mean(0) - x[:6].mean(0)),
        unit(abs(np.diff(x, axis=0)).mean(0)),
        unit(x.std(0)),
    ]


class Readout:
    def __init__(self, directory=None):
        directory = directory or Path(__file__).resolve().parent / "weights"
        self.params = []
        for lang in range(4):
            with np.load(
                directory / f"research_{lang}.npz", allow_pickle=False
            ) as cache:
                self.params.append(dict(cache))

    def score(self, lang, prior, channels, slots):
        if lang not in range(4) or prior not in [0, 1]:
            raise ValueError("route")
        model = self.params[lang]
        sizes = [2560, 5120] * (2 if lang == 1 else 1)
        if len(slots) != len(sizes) or channels.shape != (5, len(sizes)):
            raise ValueError("order")
        if not np.isfinite(channels).all():
            raise ValueError("nonfinite scores")
        f = list(zip(*(feature(s, n) for s, n in zip(slots, sizes))))
        vec = [np.concatenate(part).astype(float) for part in f]
        z = np.array(
            [
                [model[f"w{i}_{j}"] @ x + model[f"b{i}_{j}"] for j, x in enumerate(vec)]
                for i in range(5)
            ]
        )
        p = expit(
            np.c_[np.full(5, prior), channels, z] @ model["coef"] + model["bias"]
        ).mean()
        if not np.isfinite(p):
            raise ValueError("nonfinite posterior")
        return p, z.mean(0)

    def __call__(self, lang, prior, base, channels, slots):
        if base not in [0, 1]:
            raise ValueError("V37 label")
        if prior != base:
            return int(base)
        try:
            p, states = self.score(lang, prior, channels, slots)
        except (ValueError, TypeError, AttributeError, FloatingPointError):
            return int(base)
        if ((1 - 2 * base) * states > 0).all() and (1 - p if base else p) >= 0.8:
            return 1 - int(base)
        return int(base)
