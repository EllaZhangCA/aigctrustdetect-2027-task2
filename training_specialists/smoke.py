"""Check specialist fitting and feature order on artificial passages only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_specialists import (
    SimpleNamespace,
    np,
    prepare,
    fit_pair,
    fit_decision,
    features,
    lay,
    norm,
    reflow,
)
from review import _approval_features, _margins, pure, feat


def main():
    rng = np.random.default_rng(3400)
    text = []
    groups = []
    langs = []
    labels = []
    for r, start in ((1, 0x0641), (2, 0x4E00)):
        for i in range(25):
            for j in range(6):
                words = [
                    "".join(chr(start + int(a)) for a in rng.integers(0, 10, 6))
                    for _ in range(20)
                ]
                sep = " " if r == 1 else ""
                text.append(
                    "\n".join(sep.join(words[k : k + 5]) for k in range(0, 20, 5))
                )
                groups.append(25 * r + i)
                langs.append(r)
                labels.append(int(j != 0))
    g = np.asarray(groups)
    n = len(g)
    d = SimpleNamespace(
        text=text, group=g, routes=np.array(langs), y=np.array(labels), fold=g % 5
    )
    for r in (1, 2):
        ix = np.flatnonzero(d.routes == r)
        tr = ix[d.fold[ix] != 0]
        ev = ix[d.fold[ix] == 0]
        assert set(g[tr]).isdisjoint(g[ev])
        pair, raw, cal, alphabetic = fit_pair(d, tr, ev, r, prepare(d, r, ix))
        normalized, body = pair
        for j in (0, 1):
            t = d.text[ev[j]]
            for u, ref in [(t, raw), (reflow(t, r), cal)]:
                pred = _margins(norm(u, r), r, [normalized], lay(u)[None])
                # The historical replay used np.allclose(..., atol=1e-7).
                # Single and batched float32 linear predictions can round differently.
                np.testing.assert_allclose(pred[0], ref[j], rtol=1e-5, atol=1e-7)
            if r == 2:
                val = _margins(pure(t, r), 2, [body], feat(t)[None], body=True)[0]
                np.testing.assert_allclose(val, alphabetic[j, :3], rtol=0, atol=1e-7)
            else:
                np.testing.assert_allclose(
                    body[0].decision_function([pure(t, r)]), alphabetic[j]
                )
    states = {v: rng.integers(0, 2, (n, 5)) for v in ("raw", "cal")}
    scores = rng.normal(size=(n, 4))
    scores[d.routes == 2, 2:] = 0
    sp = [{v: rng.normal(size=(n, 3)) for v in states} for _ in range(5)]
    bodies = [{"raw": rng.normal(size=(n, 4))} for _ in range(5)]
    model, report, details = fit_decision(d, states, scores, sp, bodies)
    assert model[0] is not None and report["fit"] and details["zh_n"] == 150
    z = states["raw"]
    s = sp[0]["raw"]
    length = np.full(n, 120)
    expected = np.vstack(
        [_approval_features(z[i], d.routes[i], 120, s[i], scores[i]) for i in range(n)]
    )
    np.testing.assert_array_equal(features(z, d.routes, length, s, scores)[0], expected)
    print("Normalized, body, layout and approval checks passed.")


if __name__ == "__main__":
    main()
