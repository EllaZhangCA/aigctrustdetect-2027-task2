"""CPU regression checks for frozen decisions. No backbone, data or service needed."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import predict
from action import Readout
from policy import gate4
import joblib
import numpy as np


class Decisions(unittest.TestCase):
    def setUp(self):
        self.head = Readout.__new__(Readout)

    def decide(self, original, base, probability, votes):
        self.head.score = Mock(return_value=(probability, np.array(votes)))
        return self.head(0, original, base, None, None)

    def test_earlier_change_is_final(self):
        self.assertEqual(self.decide(1, 0, 0.99, [1, 1]), 0)
        self.head.score.assert_not_called()
        self.assertEqual(self.decide(0, 1, 0.01, [-1, -1]), 1)
        self.head.score.assert_not_called()

    def test_probability_and_both_margins(self):
        for base, p, below, direction in [(0, 0.80, 0.7999, 1), (1, 0.20, 0.2001, -1)]:
            both = [direction, direction]
            self.assertEqual(self.decide(base, base, p, both), 1 - base)
            self.assertEqual(self.decide(base, base, below, both), base)
            for second in (0, -direction):
                self.assertEqual(self.decide(base, base, p, [direction, second]), base)

    def test_bad_readout_does_not_override(self):
        self.head.score = Mock(side_effect=ValueError("invalid"))
        for base in (0, 1):
            self.assertEqual(self.head(0, base, base, None, None), base)

    def test_rank_cut_is_strict_in_every_fold(self):
        cuts = np.ones((2, 5, 4, 2))
        for base in (0, 1):
            st = [0, 0, base, 0, 0]
            sign = 1 - 2 * base
            margins = np.full((5, 2), sign * 1.01)
            self.assertTrue(gate4(cuts, st, 0, margins, 0))
            margins[4, 0] = sign
            self.assertFalse(gate4(cuts, st, 0, margins, 0))


class FrozenComponents(unittest.TestCase):
    def test_all_readout_shapes_and_nonfinite_values(self):
        readout = Readout()
        for script in range(4):
            widths = [2560, 5120] * (2 if script == 1 else 1)
            states = [np.zeros((12, n), np.uint16) for n in widths]
            margins = np.zeros((5, len(widths)))
            p, votes = readout.score(script, 0, margins, states)
            self.assertTrue(0 <= p <= 1 and np.isfinite(votes).all())
            states[0][0, 0] = 0x7F80
            with self.assertRaises(ValueError):
                readout.score(script, 0, margins, states)
            with self.assertRaises(ValueError):
                readout.score(script, 0, np.full_like(margins, np.nan), states)

    def test_frozen_rank_thresholds(self):
        cuts, _ = joblib.load(predict.Z / "policy.joblib")
        from verify import read_table
        for row in read_table("logs/direction_cuts.csv"):
            i = (4, 14).index(int(row["size_B"]))
            k, r, t = (int(row[h]) for h in ("fold", "route", "target"))
            self.assertEqual(cuts[i, k, r, t], float(row["strict_cut"]))

    def test_cpu_path_with_fixed_worker_reply(self):
        detector = predict.Detector.__new__(predict.Detector)
        detector.v = predict.b.Judge(joblib.load(predict.Z / "full23.joblib"))
        detector.review = predict.Review(predict.Z)
        detector.send = lambda text, script, prior: (
            np.zeros((5, 2)), np.zeros((5, 2)), int(prior)
        )
        examples = [
            "\n".join([s] * 4) for s in (
                "αβγ δε ζ ηθ ικλ μνξ οπρ στυ φχψω",
                "أبج دهو زحط يكل منس عفص قرش تثخ",
                "甲乙丙丁戊己庚辛壬癸，子丑寅卯辰巳午未申酉戌亥。",
                "abc def ghi jkl mno pqr stu vwx yz",
            )
        ]
        self.assertEqual([predict.b.route(t) for t in examples], list(range(4)))
        first = [detector.predict_one(t) for t in examples]
        self.assertEqual(first[::-1], [detector.predict_one(t) for t in examples[::-1]])
        with self.assertRaises(ValueError):
            detector.predict_one("  ")


if __name__ == "__main__":
    unittest.main()
