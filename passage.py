"""Language routing, character statistics, layout checks and the baseline decision."""

import re, unicodedata, unicodedata as ud
from functools import lru_cache
from collections import Counter
from hashlib import sha256
from math import log
from statistics import median
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


@lru_cache(65536)
def letter(c):
    if not c.isalpha():
        return -1
    name = ud.name(c, "")
    for i, s in enumerate(("GREEK", "ARABIC", "CJK", "LATIN")):
        if s in name:
            return i
    return -1


def route(t):
    a = [0] * 5
    for c in t:
        a[letter(c)] += 1
    return max(range(4), key=a.__getitem__) if sum(a[:4]) else 3


def codes(t):
    return np.frombuffer(t.encode("utf-32le"), dtype="<u4").astype(np.uint64)


def grams(t, max_n=5):
    x = codes(t)
    g = x + 1
    for k in range(1, max_n + 1):
        if k > 1:
            g = g[:-1] * np.uint64(1000003) + x[k - 1 :] + 1
        h = (g ^ (g >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> 27)) * np.uint64(0x94D049BB133111EB)
        yield h ^ (h >> 31)


@lru_cache(65536)
def cat(c):
    return ud.category(c)[0]


def perturb(t, key):
    if key == "raw":
        return t
    if key in ("no_marks", "clean", "canonical"):
        t = "".join(c for c in ud.normalize("NFD", t) if cat(c) != "M")
    if key in ("no_punct", "clean", "canonical"):
        t = "".join(
            (" " if key == "canonical" else "") if cat(c) == "P" else c for c in t
        )
    if key in ("no_format", "clean", "canonical"):
        t = " ".join(
            "".join(
                c if c.isspace() or cat(c) not in "CSN" else " " for c in t.casefold()
            ).split()
        )
        if route(t) == 2:
            t = "".join(t.split())
    return t


def row(t, bits=19):
    a = np.concatenate(list(grams(t, 4))[1:])
    z = (a & ((1 << bits) - 1)).astype(np.int32)
    v, c = np.unique(z, return_counts=True)
    return v, 1 + np.log(c).astype(np.float32)


def char_matrix(texts, bits=19):
    idx = []
    data = []
    ip = [0]
    for t in texts:
        v, c = row(t, bits)
        idx.append(v)
        data.append(c)
        ip.append(ip[-1] + len(c))
    return csr_matrix(
        (np.concatenate(data), np.concatenate(idx), np.array(ip, "i")),
        shape=(len(idx), 1 << bits),
    )


def tfidf(x, idf):
    x = x.copy()
    x.data *= idf[x.indices]
    x.eliminate_zeros()
    return normalize(x, copy=False)


def transform(t, key):
    if key == "space":
        s = " ".join(t.split())
        return "".join(s.split()) if route(t) == 2 else s
    return perturb(t, key)


BITS = (16, 18, 20, 21)


def gram_keys(t):
    if not t:
        t = " "
    x = list(grams(t, len(BITS)))
    keys = np.zeros((len(x), len(t)), np.int32)
    for k, (a, b) in enumerate(zip(x, BITS)):
        keys[k, k:] = (a & ((1 << b) - 1)).astype(np.int32)
    # negative = missing prefix, handled explicitly, never train on padding
    for k in range(1, len(BITS)):
        keys[k, :k] = -1
    return keys


def packed(texts):
    keys = [gram_keys(t) for t in texts]
    begins = np.cumsum([0] + [a.shape[1] for a in keys])
    return np.concatenate(keys, axis=1), begins


def estimates(tables, p, ablated=False):
    # Two Witten-Bell-like interpolated count predictors, fixed pseudo-count 5.
    keys, start = p
    n = np.diff(start)

    def mean(v):
        return np.add.reduceat(v, start[:-1], dtype=np.float64) / n

    f = []
    previous = [None, None]
    for k, idx in enumerate(keys):
        valid = idx >= 0
        ll = []
        hit = []
        for a in (0, 1):
            table = tables[a][k]
            num = table[idx].astype("f")
            if k == 0:
                prob = (num + 0.01) / (int(table.sum()) + 0.01 * len(table))
            else:
                den = tables[a][k - 1][np.roll(keys[k - 1], 1)].astype("f")
                prob = (num + 5 * previous[a]) / (den + 5)
                np.minimum(prob, 1.0, out=prob)
                prob[~valid] = previous[a][~valid]
            previous[a] = prob
            ll.append(np.log(prob))
            hit.append((num > 0) & valid)
        h, m = ll
        r = m - h
        f.extend(
            [
                mean(h),
                mean(m),
                mean(r),
                mean(r * r),
                mean(r > 0),
                mean(r > 1),
                mean(r < -1),
                mean(r > 2.5),
                mean(r < -2.5),
                mean(np.maximum(r, 0)),
                mean(np.minimum(r, 0)),
                mean(hit[0]),
                mean(hit[1]),
                mean(hit[0] & ~hit[1]),
                mean(hit[1] & ~hit[0]),
                mean(~hit[0] & ~hit[1] & valid),
                mean(h * h),
                mean(m * m),
            ]
        )
    return np.array(f, dtype=np.float32).T


def cadence(t):
    chunks = []
    chunk = ""
    for c in t:
        if cat(c) == "P" or c in "\r\n":
            if chunk:
                chunks.append(chunk)
                chunk = ""
        elif c.isalpha():
            chunk += c
    if chunk:
        chunks.append(chunk)
    return chunks


def regular(q):
    n = len(q)
    return max(Counter(map(len, q)).values(), default=0) / n if n >= 6 else 0


BLOCKS = ("core", "function", "edge", "rhythm", "punct", "marks", "format")


def ratio(x, y):
    return x / max(y, 1)


def spread(values):
    n = len(values)
    if not n:
        return [0.0] * 5
    a = sum(values) / n
    return [
        a,
        (max(0, sum(v * v for v in values) / n - a * a)) ** 0.5,
        min(values),
        max(values),
        ratio(sum(x == y for x, y in zip(values, values[1:])), n - 1),
    ]


def dist(items):
    c = Counter(items)
    n = max(1, sum(c.values()))
    return [
        len(c) / n,
        max(c.values(), default=0) / n,
        sum(i == 1 for i in c.values()) / n,
        log(n) - sum(i * log(i) for i in c.values()) / n,
        sum(i * (i - 1) for i in c.values()) / max(1, n * (n - 1)),
    ]


def stats(t, r):
    # Measure punctuation separately. Core uses normalized letters only.
    raw = ud.normalize("NFD", t.casefold())
    n = max(1, len(raw))
    clean = "".join(c for c in raw if c.isalpha() or c.isspace())
    letters = "".join(clean.split())
    w = list(letters) if r == 2 else clean.split()
    prefix = [s[:2] for s in w]
    suffix = [s[-2:] for s in w]
    chunks = ["".join(c for c in s if c.isalpha()) for s in cadence(raw)]
    chunks = [s for s in chunks if s]
    q = list(map(len, chunks))
    p = [c for c in t if cat(c) == "P"]
    m = [c for c in raw if cat(c) == "M"]
    places = [int(cat(c) == "M") for c in raw]
    z = [len(s) for s in t.splitlines() if s.strip()]

    def frac_adj(x, k=1):
        return ratio(sum(a == b for a, b in zip(x, x[k:])), len(x) - k)

    def parallel(a, b):
        return ratio(sum(x == y for x, y in zip(a, b)), max(len(a), len(b)))

    features = {
        "core": spread(list(map(len, w)))
        + dist(w)
        + dist(letters)
        + dist(zip(letters, letters[1:]))
        + dist(zip(w, w[1:]))
        + [frac_adj(w), frac_adj(w, 2)],
        "edge": dist(suffix) + dist(prefix) if r != 2 else [],
        "rhythm": spread(q)
        + [regular(chunks), frac_adj(q, 2), len(q) / n]
        + dist(zip(q, q[1:]))
        + dist(a[:1] for a in chunks)
        + dist(a[-1:] for a in chunks)
        + [frac_adj([a[:1] for a in chunks]), frac_adj([a[-1:] for a in chunks])]
        + spread([parallel(a, b) for a, b in zip(chunks, chunks[1:])]),
        "marks": [len(m) / n, sum(i * j for i, j in zip(places, places[1:])) / n]
        + dist(m)
        + spread([sum(cat(c) == "M" for c in s) / len(s) for s in raw.split()])
        + [ratio(sum(cat(s[-1]) == "M" for s in raw.split()), len(w))],
        "punct": [len(p) / n]
        + dist(p)
        + dist(zip(p, p[1:]))
        + [int(cat(t[-1:]) == "P") if t else 0],
        "format": [
            log(n),
            sum(c.isspace() for c in t) / n,
            t.count(" ") / n,
            t.count("\n") / n,
            len(re.findall(r"\s{2,}", t)) / n,
            sum(c.isupper() for c in t) / n,
            sum(cat(c) in "NSC" and not c.isspace() for c in t) / n,
            len(re.findall(r"\s[^\w\s]", t)) / n,
            len(re.findall(r"[^\w\s]\s", t)) / n,
        ]
        + spread(z),
    }
    counts = {"function": Counter(w), "marks": Counter(m), "punct": Counter(p)}
    if r == 2:
        counts["rhythm"] = Counter(
            ["B" + s[0] for s in chunks] + ["E" + s[-1] for s in chunks]
        )
    else:
        counts["edge"] = Counter("E" + s for s in suffix)
        if r == 1:
            counts["edge"].update("B" + s for s in prefix)
    return features, counts


def feature_key(block, token):
    """Index a lexical feature without storing the literal vocabulary."""
    return sha256(("state-review-v1\0" + block + "\0" + token).encode("utf-8")).hexdigest()


def encode(rows, vocab):
    result = {}
    names = []
    for k in BLOCKS:
        vs = vocab.get(k, [])
        a = []
        for f, c in rows:
            z = f.get(k, [])
            if vs:
                d = {feature_key(k, word): count for word, count in c.get(k, {}).items()}
                den = max(1, sum(d.values()))
                z = (
                    z
                    + [sum(d.get(w, 0) for w in vs) / den]
                    + [d.get(w, 0) / den for w in vs]
                )
            a.append(z)
        result[k] = np.array(a, dtype=np.float32)
        names.extend(
            [k + "_" + str(i) for i in range(len(a[0]) - len(vs))]
            + [k + "@" + v for v in vs]
        )
    return result, names


def concat(a, blocks=BLOCKS):
    return np.column_stack([a[k] for k in blocks])


def lin_score(model, x):
    idf, w, b = model
    return tfidf(x, idf) @ w + b


def stack(x, clean):
    return np.column_stack([x, clean])


def lines(t):
    return [w for w in t.splitlines() if any(c.isalpha() for c in w)]


def div(a, b):
    return a / max(b, 1)


def bound(t, l):
    v = lines(t) or [""]
    n = len(v)
    q = [len(x) for x in v]
    words = t.split()
    p = len(words)
    sentence = [
        s for s in re.split(r"[\r\n]|[^\w\s\u0300-\u036f\u064b-\u065f]", t) if s.strip()
    ]
    a = sentence or [""]

    def units(x):
        return len(x.strip()) if l == 2 else len(x.split())

    # prefix mass before final unit, in letters (CJK) or whitespace words.
    base = units(t)
    ends = [
        p,
        base,
        units(a[0]),
        units(a[-1]),
        base - units(a[-1]),
        len(words[0]) if p else 0,
        len(words[-1]) if p else 0,
        len(a),
        int(bool(t) and t[0].isupper()),
        int(bool(t) and t[-1].isalpha()),
        n,
        len(t.splitlines()) - n,
        q[0],
        q[-1],
        sum(q[:-1]),
        len(v[0].split()),
        len(v[-1].split()),
        len(t) - q[-1],
        div(q[-1] * n, sum(q)),
        div(len(v[-1].split()) * n, p),
        int(n > 1 and q[-1] == min(q)),
        int(n > 1 and q[0] == min(q)),
    ]
    return [int(n >= 2 and n % 2 == 1)], ends


def boundary(t, l):
    return sum(bound(t, l), [])


def tidy(t):
    return re.sub(r"[^\S\r\n]+", " ", t.replace("\r\n", "\n").replace("\r", "\n"))


def assemble(texts, l, v, raw, clean, lin):
    a = estimates(raw, packed(texts))
    b = estimates(clean, packed(transform(t, "clean") for t in texts))
    st, _ = encode([stats(t, l) for t in texts], v)
    return np.column_stack([a, concat(st), lin_score(lin, char_matrix(texts)), b])


def structure(t):
    n = max(1, len(t))
    ws = re.findall(r"\s+", t)
    a = t.splitlines()
    rows = [q.strip() for q in a if q.strip()] or [""]
    count = len(rows)
    w = [len(q) for q in rows]
    let = [sum(c.isalpha() for c in line) for line in rows]

    def stats_width(z):
        mid = max(1, median(z))
        low = sorted(z)
        big = low[-1]
        second = low[-2] if len(low) > 1 else big
        mad = median([abs(i - mid) for i in z])
        dif = [abs(i - j) for i, j in zip(z, z[1:])] or [0]
        sums = [abs(i + j - mid) for i, j in zip(z, z[1:])] or [mid]
        return [
            mid,
            low[0] / mid,
            low[min(1, len(z) - 1)] / mid,
            big / mid,
            second / mid,
            (big - second) / mid,
            mad / mid,
            max(dif) / mid,
            median(dif) / mid,
            min(sums) / mid,
            z[0] / mid,
            z[-1] / mid,
            sum(v == mid for v in z) / len(z),
            sum(v < 0.7 * mid for v in z) / len(z),
            sum(v > 1.4 * mid for v in z) / len(z),
            (big - mid) / (mad + 1),
            (mid - low[0]) / (mad + 1),
        ]

    return np.array(
        [
            count,
            len(a) - count,
            len(ws) / n,
            t.count(" ") / n,
            t.count("\n") / n,
            t.count("\t") / n,
            t.count("\r") / n,
            sum(c.isspace() and c not in " \t\r\n" for c in t) / n,
            max(map(len, ws), default=0),
            sum(len(w) > 1 for w in ws) / n,
            sum(x.endswith((" ", "\t")) for x in a) / count,
            sum(x.startswith((" ", "\t")) for x in a) / count,
            sum(bool(x) and cat(x[-1]) == "P" for x in rows) / count,
        ]
        + stats_width(w)
        + stats_width(let)
        + stats_width([len(x.split()) for x in rows]),
        np.float32,
    )


def identify(model, ts):
    x = np.stack([structure(t) for t in ts])
    return model.predict(x, num_threads=1).argmax(1)


def canonical(t):
    if not any(c in t for c in "\t\r\u00a0\u3000"):
        return t
    return "\n".join(r.strip() for r in tidy(t).split("\n") if r.strip()) or t


def vector(t):
    rows = [s.strip() for s in tidy(t).split("\n") if s.strip()]
    data = []
    for a, b in zip(rows, rows[1:]):
        u, v = a[-1], b[0]
        data.append(
            [unicodedata.category(q)[0] == c for q in [u, v] for c in "PLNMZ"]
            + [
                v.isupper(),
                u.islower(),
                u in ".!?。！？；؟",
                len(a.split()[-1]),
                len(b.split()[0]),
                len(a),
                len(b),
                abs(len(a) - len(b)),
            ]
        )
    m = np.asarray(data or [[0] * 18], dtype=np.float32)
    return np.r_[structure(tidy(t)), m.min(0), m.max(0), m.mean(0)]


class Judge:
    def __init__(self, bundle):
        self.lin, self.heads = bundle

    def read(self, t):
        if type(t) != str:
            raise TypeError("expected one text")
        try:
            u = canonical(t)
            l = route(u)
            v, a, b, p, r, heads, det, vet = self.heads[l]
            x = assemble([u], l, v, a, b, self.lin)
            prior = int(p.predict(x, raw_score=True, num_threads=1)[0] > 0)
            clean = tidy(u)
            if identify(det, [clean])[0] != 0:
                return prior, "layout"
            if vet.predict(vector(u)[None, :], raw_score=True, num_threads=1)[0] > 0:
                return prior, "line"
            block = x if u == clean else assemble([clean], l, v, a, b, self.lin)
            q = stack(block, np.array([boundary(clean, l)]))
            second = int(r.predict(q, raw_score=True, num_threads=1)[0] > 0)
            if prior == second:
                return prior, "agree"
            for columns, model in heads:
                val = model.predict(x[:, columns], raw_score=True, num_threads=1)[0]
                if int(val > 0) == second:
                    return second, "supported"
            return prior, "isolated"
        finally:
            letter.cache_clear()
            cat.cache_clear()

    def __call__(self, t):
        return self.read(t)[0]


def replay(ts, l, lin, head):
    v, a, b, p, r, heads, det, vet = head
    clean = list(map(canonical, ts))
    plain = list(map(tidy, clean))
    x = assemble(clean, l, v, a, b, lin)
    h = p.predict(x, raw_score=True, num_threads=1)
    ref = h.copy()
    ix = [i for i in range(len(ts)) if ts[i] != clean[i]]
    if ix:
        ref[ix] = p.predict(
            assemble([ts[i] for i in ix], l, v, a, b, lin),
            raw_score=True,
            num_threads=1,
        )
    kind = identify(det, plain)
    risk = vet.predict(
        np.stack(list(map(vector, clean))), raw_score=True, num_threads=1
    )
    ok = np.flatnonzero((kind == 0) & (risk <= 0))
    out = h > 0
    if len(ok):
        z = x[ok].copy()
        ix = [j for j, i in enumerate(ok) if clean[i] != plain[i]]
        if ix:
            z[ix] = assemble([plain[ok[j]] for j in ix], l, v, a, b, lin)
        score = (
            r.predict(
                stack(z, np.stack([boundary(plain[i], l) for i in ok])),
                raw_score=True,
                num_threads=1,
            )
            > 0
        )
        ix = ok[score != out[ok]]
        if len(ix):
            vote = np.stack(
                [
                    m.predict(x[ix][:, cols], raw_score=True, num_threads=1) > 0
                    for cols, m in heads
                ],
                1,
            )
            out[ix] = np.where((vote != out[ix, None]).any(1), ~out[ix], out[ix])
    return np.c_[ref > 0, h > 0, out, kind, risk > 0].astype("i1")
