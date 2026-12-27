"""Arabic word boundaries, marks, end-rhyme recurrence and layout cues."""

from collections import Counter
import unicodedata as ud
import numpy as np


def summarize(seq):
    x = np.asarray(seq if len(seq) else [0], float)
    n = len(x)
    k = max(1, n // 3)
    return [
        x.mean(),
        x.std(),
        np.mean(abs(np.diff(x))) if n > 1 else 0.0,
        np.mean(x == 0),
        abs(x[:k].mean() - x[-k:].mean()),
        abs(x[::2].mean() - x[1::2].mean()) if n > 1 else 0.0,
    ]


def segment(t):
    words = []
    raw = []
    marks = []
    for w in t.split():
        a = []
        b = []
        for ch in w:
            if ch.isalpha() and ch != "ـ":
                a.append(ch)
                b.append("")
            elif ud.category(ch).startswith("M") and a:
                b[-1] += ch
        if a:
            words.append("".join(a))
            raw.append("".join(x + y for x, y in zip(a, b)))
            marks.append(b)
    if not words:
        return ["ا"], ["ا"], [[""]]
    return words, raw, marks


def word(t, ws, raw, marks):
    u = " ".join(t.split())
    bare = "".join(ws)
    size = len(bare)
    n = len(ws)
    marks_all = sum(marks, [])
    out = []
    for group in (ws, raw, [w[:2] for w in ws], [w[-2:] for w in ws]):
        c = Counter(group)
        out.extend(
            [
                len(c) / n,
                max(c.values()) / n,
                sum(a == 1 for a in c.values()) / n,
                sum(a * a for a in c.values()) / n**2,
            ]
        )
    out.extend([len(set(raw)) / len(set(ws)), len(set(zip(ws, ws[1:]))) / n])
    for seq in [
        [len(w) for w in ws],
        [len(w) for w in raw],
        [sum(map(bool, b)) / len(b) for b in marks],
        [int(bool(b[0])) for b in marks],
        [int(bool(b[-1])) for b in marks],
        [sum(bool(x) for x in b[:-1]) / max(1, len(b) - 1) for b in marks],
        [int(w.startswith("ال")) for w in ws],
        [int(w[0] in "وف") for w in ws],
        [sum(c in "اويى" for c in w) / len(w) for w in ws],
    ]:
        out += summarize(seq)
    for tok in (
        "ا",
        "و",
        "ي",
        "ى",
        "آ",
        "أ",
        "إ",
        "ء",
        "ئ",
        "ؤ",
        "ة",
        "ه",
        "ـ",
        "ً",
        "ٌ",
        "ٍ",
        "َ",
        "ُ",
        "ِ",
        "ّ",
        "ْ",
        "ٰ",
        "ٱ",
        "لا",
        "،",
        "؛",
        "؟",
        "!",
        ".",
        "...",
        "، ",
        "  ",
    ):
        out.append(u.count(tok) / size)
    for group in [
        marks_all,
        [b[0] for b in marks],
        [b[-1] for b in marks],
        [a for b in marks for a in b[1:-1]],
    ]:
        z = max(1, len(group))
        counter = Counter(group)
        nz = sum(bool(x) for x in group)
        out.extend(
            [
                len(counter),
                nz / z,
                sum(len(x) > 1 for x in group) / z,
                sum(len(x) > 2 for x in group) / z,
            ]
        )
        out.extend([counter[x] / z for x in ("َ", "ُ", "ِ", "ّ", "ْ", "ً", "ٌ", "ٍ")])
    trans = Counter(
        (int(bool(a)), int(bool(b))) for m in marks for a, b in zip(m, m[1:])
    )
    out.extend(trans[i, j] / size for i in (0, 1) for j in (0, 1))
    # Context of vowel marks, independent of the visible line endings.
    for letters in ["اويى", "ةه", "أإآءئؤ", "ل", "ن", "بفتك", "رمدس"]:
        cm = [
            (b[j], b[j - 1] if j else "")
            for w, b in zip(ws, marks)
            for j, c in enumerate(w)
            if c in letters
        ]
        out.extend([sum(bool(v[k]) for v in cm) / max(1, len(cm)) for k in (0, 1)])
    out.extend(
        [
            sum(ud.category(c).startswith(p) for c in u) / size
            for p in ("P", "N", "S", "Cf", "M")
        ]
    )
    return out


def anchors(ends, mass, words):
    """Maximum-score recurrent rhyme path. State is the last word and candidate verse length.
    Include a missed rhyme at reduced credit. No access to newline or raw length in words as a feature."""
    v = np.cumsum(mass).astype(float)
    width = np.arange(16, 61, 2, dtype=float)
    codes = {}
    keys = np.asarray([codes.setdefault(w, len(codes)) for w in ends])
    n = len(v)
    cons = np.zeros(len(width))
    score = np.zeros((n, len(width)))
    right = np.minimum(n, np.searchsorted(v, v - 132))
    for k in range(n):
        a = right[k]
        js = np.flatnonzero(keys[a:k] == keys[k]) + a
        if not len(js):
            continue
        gaps = v[k] - v[js]
        u = gaps[:, None] / width
        b = np.maximum(1.0 - ((u - 1.0) / 0.21) ** 2, 0.40 - ((u - 2.0) / 0.29) ** 2)
        # A repeated complete word is weaker evidence than a distinct rhyming word.
        b -= 0.4 * np.array([words[j] == words[k] for j in js])[:, None]
        score[k] = np.maximum(0, (score[js] + b).max(0))
        cons += np.clip(b.max(0), 0, 1)
    scale = width / max(v[-1], 32)
    top = score.max(0) * scale
    cons *= scale
    out = [
        top.max(),
        top.mean(),
        cons.max(),
        cons.mean(),
        top[-8:].max(),
        top[:8].max(),
        top.argmax() / len(width),
        np.max(score[-1] * scale),
        top.max() / (0.01 + cons.max()),
    ]
    for end in [ends[-1], Counter(ends).most_common(1)[0][0]]:
        j = np.flatnonzero(np.array(ends) == end)
        dist = np.diff(np.r_[0, v[j]])
        out.extend(
            [
                len(j) / n,
                len(set(words[h] for h in j)) / len(j),
                dist.std() / max(1, dist.mean()),
                np.mean((dist > 20) & (dist < 60)),
            ]
        )
    return out


def meter(ws, raw):
    mass = np.array([len(w) for w in ws])
    # Alternate duration proxy accounts for gemination and long vowel letters.
    q = np.array(
        [
            len(w) + a.count("ّ") + 0.45 * sum(c in "اوىي" for c in w)
            for w, a in zip(ws, raw)
        ]
    )
    concise = [w.rstrip("اويىه") or w for w in ws]
    out = anchors([w[-1] for w in ws], mass, ws)
    out += anchors([w[-2:] for w in ws], mass, ws)
    out += anchors([w[-1] for w in concise], q, ws)
    out += anchors([w[-2:] for w in raw], q, ws)
    for seq in [ws, raw, concise]:
        for n in [1, 2, 3]:
            r = [w[-n:] for w in seq]
            c = Counter(r)
            out.extend(
                [
                    c[r[-1]] / len(ws),
                    max(c.values()) / len(ws),
                    sum(k * k for k in c.values()) / len(ws) ** 2,
                ]
            )
            for window in range(3, 17):
                out.append(
                    sum(i == j for i, j in zip(r, r[window:]))
                    / max(1, len(ws) - window)
                )
    return out


def layout(t):
    lines = [w for w in t.splitlines() if w.strip()]
    if not lines:
        lines = [" "]
    tokens = [len(w.split()) for w in lines]
    sizes = [sum(ch.isalpha() for ch in row) for row in lines]
    a = [row.rstrip() for row in lines]
    out = summarize(tokens) + summarize(sizes)
    out.extend(
        [
            min(tokens),
            max(tokens),
            min(sizes),
            max(sizes),
            len(lines) % 2,
            float(len(lines) == 1),
            sum("  " in v.strip() for v in lines) / len(lines),
            sum(len(row) != len(row.strip()) for row in lines) / len(lines),
        ]
    )
    for seq in (a, ["".join(c for c in row if c.isalpha()) for row in a]):
        for n in [1, 2]:
            c = [row[-n:] for row in seq]
            for phase in [c, c[1::2], c[::2]]:
                out.extend(
                    [
                        max(Counter(phase).values(), default=0) / max(len(phase), 1),
                        sum(i == j for i, j in zip(phase, phase[1:]))
                        / max(1, len(phase) - 1),
                    ]
                )
    return out


def content(t):
    w, r, m = segment(t)
    return word(t, w, r, m), meter(w, r)
