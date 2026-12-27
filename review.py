"""CPU review of one passage with two five-member neural committees.

Label 1 denotes generated text. The initial classifier supplies the five-element
state. The two input arrays contain general and word-preserving margins in
that order. Only the Arabic route uses the word-preserving column.
"""

from pathlib import Path
import unicodedata as ud

import joblib
import numpy as np
from scipy.special import expit

import passage
import prosody
from policy import choose, gate4


def norm(s, r):
    return ("" if r == 2 else " ").join(s.split())


def lay(s):
    return passage.vector(s).astype(np.float32)


def pure(t, r):
    return ("" if r == 2 else " ").join(
        "".join(c for c in a if c.isalpha())
        for a in t.split()
        if any(c.isalpha() for c in a)
    )


def feat(t):
    """Punctuation density and line-length variation in the original layout."""
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    lens = np.array([len(x) for x in lines] or [0], float)

    def seq(a):
        return [len(a), np.mean(a), np.std(a), np.min(a), np.max(a), np.median(a)]

    a = np.array(
        [sum(ud.category(c).startswith("P") for c in row) for row in lines] or [0]
    )
    end = [row[-1] for row in lines[:-1]]
    z = [
        np.mean([c in vocab for c in end]) if end else 0
        for vocab in ("。！？!?", "；;，,、：:", "」』”’）】")
    ]
    num = sum(ud.category(c).startswith("P") for c in end)
    blank = sum(not v.strip() for v in t.splitlines())
    x = [
        *seq(lens),
        *seq(a),
        *z,
        num / max(1, len(end)),
        blank / max(1, len(lines)),
        np.mean(lens < 20),
        np.std(lens) / (1 + np.mean(lens)),
        np.mean(np.abs(np.diff(lens))) if len(lens) > 1 else 0,
        np.mean([x[:1].isspace() for x in t.splitlines() if x.strip()] or [0]),
    ]
    return np.array(x, np.float32)


def sentence(t):
    """Check whether varied lines end mostly in punctuation."""
    rows = [z.strip() for z in t.splitlines() if z.strip()]
    if len(rows) < 3:
        return False
    lengths = list(map(len, rows))
    n = sum(ud.category(z[-1]).startswith("P") for z in rows[:-1])
    return max(lengths) - min(lengths) >= 8 and 2 * n >= len(rows) - 1


def _margins(text, language, models, layout, body=False):
    """Share the deterministic passage features across the five fitted vocabularies."""
    grams = passage.packed([text])
    row = passage.stats(text, language)
    edge = np.array([passage.boundary(text, language)])
    scores = []
    for vocab, table, tree, linear, detector in models:
        lm = passage.estimates(table, grams)
        style = passage.concat(passage.encode([row], vocab)[0])
        features = np.column_stack((lm, style, edge))
        scores.append(
            [
                tree.predict(features, raw_score=True, num_threads=1)[0],
                linear.decision_function([text] if body else lm)[0],
                detector.predict(layout, num_threads=1)[0],
            ]
        )
    return np.asarray(scores)


def _approval_features(st, language, length, specialist, neural):
    target = 1 - int(st[2])
    sign = 2 * target - 1
    tree, linear, layout = specialist
    tree *= sign
    linear *= sign
    q4, q14, w4, w14 = neural * sign
    risk = bool(st[3] or st[4])
    return np.array(
        [
            [
                target,
                language == 1,
                np.log1p(length),
                risk,
                st[3] != 0,
                st[4] != 0,
                st[0] != st[2],
                st[1] != st[2],
                tree,
                linear,
                layout,
                q4,
                q14,
                w4,
                w14,
                min(q4, q14),
                min(w4, w14),
                abs(q4 - q14),
                tree * risk,
                tree * layout,
                layout * target,
                layout * (language == 1),
                min(q4, q14) * risk,
            ]
        ]
    )


def _joint_features(sign, specialists, neural, body):
    margins = sign * np.column_stack([specialists[:, :2], body[:, :2], neural[:, :2]])
    norm_tree, linear, body_tree, svm, q4, q14 = margins.T
    return np.column_stack(
        [
            margins,
            np.minimum(q4, q14),
            np.minimum(norm_tree, body_tree),
            np.maximum(norm_tree, body_tree),
            abs(body_tree - norm_tree),
            abs(q14 - q4),
            norm_tree > 0,
            (norm_tree > 0) * linear,
            (body_tree > 0) * svm,
        ]
    )


def _passes(probability, index):
    return probability >= 0.8 if index == 0 else probability > 0.5


def _stable(models, features):
    """Compare the full fit and each of the five deletion fits."""
    for index, model in enumerate(models):
        if model is None:
            return False
        p = np.mean([model.predict_proba(row[None])[0, 1] for row in features])
        if not _passes(p, index):
            return False
    return True


class Review:
    def __init__(self, weights_dir):
        weights = Path(weights_dir)
        self.policy = joblib.load(weights / "policy.joblib")
        self.judge, self.directional = joblib.load(weights / "decision.joblib")
        self.committee = {
            r: [joblib.load(weights / f"committee{r}_{k}.joblib") for k in range(5)]
            for r in (1, 2)
        }
        self.reciprocal = joblib.load(weights / "judges35.joblib")
        self.pooled = joblib.load(weights / "judges36.joblib")
        self.arabic, self.prosody_judges = joblib.load(weights / "deployment.joblib")

    def _body(self, t, r):
        text = pure(t, r)
        models = [m for _, m in self.committee[r]]
        if r == 1:
            return np.array([[m[0].decision_function([text])[0]] for m in models])
        return _margins(text, r, models, feat(t)[None], body=True)

    def _proposal(self, st, r, length, specialists, neural):
        """A proposal needs layout damage, a positive vote and no joint countervote."""
        sign = 1 - 2 * int(st[2])
        if (
            self.judge is None
            or specialists[:, 0].mean() * sign <= 0
            or specialists[:, 2].mean() < 0.8
        ):
            return False
        q = neural.mean(0) * sign
        counter = (q[2:] < 0).all() if r == 1 else specialists[:, 1].mean() * sign < 0
        if (q[:2] < 0).all() and counter:
            return False
        scores = [
            self.judge.predict_proba(_approval_features(st, r, length, s, z))[0, 1]
            for s, z in zip(specialists, neural)
        ]
        return np.mean(scores) >= 0.8

    def _arabic_confirmation(self, base, specialists, neural, body):
        _, judge, reference = self.directional
        score = np.array(
            [
                judge.decision_function(np.r_[q, s[:2], b[0]][None])[0]
                for q, s, b in zip(neural, specialists, body)
            ]
        )
        p = expit((1 - 2 * base) * score).mean()
        values = reference[1 - base]
        tail = (1 + len(values) - np.searchsorted(values, p, side="left")) / (
            1 + len(values)
        )
        return p > 0.5 and tail <= (0.01 if base == 0 else 0.05)

    def _arabic_prosody(self, t, specialists, neural, body):
        """Additional Arabic human proposals require both layout detectors."""
        if not self.prosody_judges or specialists[:, 2].mean() < 0.8:
            return False
        x = np.asarray([prosody.layout(t)], dtype=np.float32)
        layout = [models[-1].predict(x, num_threads=1)[0] for models in self.arabic]
        if np.mean(layout) < 0.5:
            return False
        parts = [np.asarray([a], dtype=np.float32) for a in prosody.content(t)]
        votes = np.array(
            [
                [
                    model.predict(part, raw_score=True, num_threads=1)[0]
                    for model, part in zip(models[:2], parts)
                ]
                for models in self.arabic
            ]
        )
        if (votes.mean(0) <= 0).all():
            return False
        x = np.column_stack((votes, -specialists[:, :2], -body[:, :1], -neural))
        return expit(self.prosody_judges["main"].decision_function(x)).mean() >= 0.8

    def _chinese(self, t, base, specialists, neural, body):
        """V34 to V36. Each stage keeps any earlier approved correction."""
        sign = 1 - 2 * base
        norm_vote = specialists[:, 0].mean() * sign > 0
        body_vote = body[:, 0].mean() * sign > 0
        body_damage = body[:, 2].mean() >= 0.9
        multiline = sum(bool(row.strip()) for row in t.splitlines()) >= 3
        if norm_vote and body_vote and multiline and body_damage:
            judge = self.directional[0]
            p = np.mean(
                [expit(sign * judge.decision_function(a[None, :2]))[0] for a in body]
            )
            if p >= 0.9:
                return 1 - base
        if not multiline or not (
            body_damage or specialists[:, 2].mean() >= 0.8 or sentence(t)
        ):
            return base
        support = (neural[:, :2].mean(0) * sign > 0).all()
        if norm_vote != body_vote:
            target = 1 - base
            first, second, roles = self.reciprocal
            features = _joint_features(sign, specialists, neural, body)
            if _stable((first[target, k] for k in range(-1, 5)), features):
                if support:
                    return target
                eligible, _ = roles[target, int(norm_vote)]
                columns = [0, 1, 2, 3, 7, 8, 9, 11, 12, 13]
                models = (second.get((target, k, "second")) for k in range(-1, 5))
                if eligible and _stable(models, features[:, columns]):
                    return target
        if base == 1 and (norm_vote or support):
            x = -np.column_stack((specialists[:, :2], body[:, :2], neural[:, :2]))
            for k in range(6):
                judge = self.pooled.get(("main", k))
                if judge is None:
                    return base
                p = judge.predict_proba(x)[:, 1].mean()
                if not _passes(p, k):
                    return base
            return 0
        return base

    def decide(self, t, r, st, u, v):
        """Return the V37 decision. Inputs must refer to the same single document."""
        if not isinstance(t, str) or not t.strip() or r not in (0, 1, 2, 3):
            raise ValueError("Expected a nonempty passage and a valid language route")
        st = np.asarray(st, dtype=int)
        u, v = (np.asarray(a, dtype=float) for a in (u, v))
        if st.shape != (5,) or st[2] not in (0, 1):
            raise ValueError("Expected a five-element classifier state")
        if any(a.shape != (5, 2) or not np.isfinite(a).all() for a in (u, v)):
            raise ValueError("Expected two finite 5 by 2 margin arrays")
        length = len("".join(t.split()))
        active = gate4(self.policy[0], st, r, u, 0) and gate4(
            self.policy[0], st, r, v, 1
        )
        base = int(choose(self.policy, st, r, length, u, v))
        if active or r not in (1, 2):
            return base
        neural = np.column_stack((u[:, 0], v[:, 0], u[:, 1], v[:, 1]))
        try:
            specialists = _margins(
                norm(t, r), r, [m for m, _ in self.committee[r]], lay(t)[None]
            )
            if r == 1 and specialists[:, 2].mean() < 0.8:
                return base
            proposed = self._proposal(st, r, length, specialists, neural)
            if r == 2:
                if proposed:
                    return 1 - base
                if sum(bool(row.strip()) for row in t.splitlines()) < 3:
                    return base
                return self._chinese(t, base, specialists, neural, self._body(t, r))
            if not proposed and not base:
                return base
            body = self._body(t, r)
            if proposed and self._arabic_confirmation(base, specialists, neural, body):
                return 1 - base
            if base == 1 and self._arabic_prosody(t, specialists, neural, body):
                return 0
            return base
        finally:
            passage.letter.cache_clear()
            passage.cat.cache_clear()
