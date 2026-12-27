"""Exercise both CPU training functions on synthetic data only."""

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from fit_first import fit_first
from fit_policy import fit_policy
from passage import Judge


def run():
    rng = np.random.default_rng(61)
    alphabet = [0x03B1, 0x0627, 0x4E00, 0x0061]
    text, languages, groups, labels = [], [], [], []
    for lang, start in enumerate(alphabet):
        for i in range(10):
            for j in range(6):
                words = [
                    "".join(chr(start + int(token)) for token in rng.integers(0, 12, 5))
                    for _ in range(16)
                ]
                text.append(" ".join(words[:8]) + "\n" + " ".join(words[8:]))
                languages.append(lang)
                groups.append(10 * lang + i)
                labels.append(int(j != 0))
    groups = np.array(groups)
    folds = groups % 5
    languages = np.asarray(languages)
    model = Judge(fit_first(text, labels, groups, folds))
    assert all(model(t) in (0, 1) for t in text[::60])
    n = len(text)
    states = rng.integers(0, 2, (n, 5))
    scores = rng.normal(size=(n, 4))
    scores[languages != 1, 2:] = 0
    cuts, judges = fit_policy(
        labels, groups, languages, np.full(n, 80), folds, states, states, scores
    )
    assert np.isposinf(cuts).all() and all(m is not None for m in judges.values())
    print("Synthetic first-stage and policy fits passed.")


if __name__ == "__main__":
    run()
