"""Small CPU checks with synthetic vectors and no model files."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_review import fit_route, views, np, expit


class ReviewFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1729)
        self.group = np.repeat(np.arange(20), 3)
        self.fold = self.group % 5
        self.y = np.tile([0, 1, 1], 20)
        self.prior = rng.integers(0, 2, len(self.group))
        self.margins = rng.normal(size=(len(self.group), 4))
        self.bits = []
        for width in (8, 16, 8, 16):
            x = rng.normal(size=(len(self.group), 12, width)).astype(np.float32)
            self.bits.append((x.view(np.uint32) >> 16).astype(np.uint16))

    def fit(self, n, labels):
        return fit_route(labels, self.group, self.fold, self.prior,
                         self.margins[:, :n], self.bits[:n])

    def test_compilation_and_alignment(self):
        for n in (2, 4):
            p, scores = self.fit(n, self.y)
            self.assertEqual(len(p), 22)
            self.assertEqual(p["coef"].shape, (n + 3,))
            terms = list(zip(*(views(bits) for bits in self.bits[:n])))
            for k in range(5):
                ev = self.fold == k
                for j in (0, 1):
                    z = np.hstack(terms[j])[ev] @ p[f"w{k}_{j}"] + p[f"b{k}_{j}"]
                    np.testing.assert_allclose(z, scores[ev, j], atol=1e-8, rtol=0)
            design = np.column_stack([self.prior, self.margins[:, :n], scores])
            self.assertTrue(np.isfinite(expit(design @ p["coef"] + p["bias"])).all())

    def test_held_labels_do_not_change_their_ridge_scores(self):
        labels = self.y.copy()
        held = self.fold == 2
        labels[held] = 1 - labels[held]
        _, a = self.fit(2, self.y)
        _, b = self.fit(2, labels)
        np.testing.assert_allclose(a[held], b[held], atol=1e-12, rtol=0)

    def test_cross_fold_source_is_rejected(self):
        self.group[0] = self.group[3]
        with self.assertRaisesRegex(ValueError, "Source spans"):
            self.fit(2, self.y)

    def test_bad_margin_is_rejected(self):
        self.margins[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "margin"):
            self.fit(2, self.y)


if __name__ == "__main__":
    unittest.main()
