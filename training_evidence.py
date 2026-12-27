"""Summarize rule inputs on development sources from the official training file."""

import hashlib
import json
from pathlib import Path
import re
import sys
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from passage import canonical, route, tidy, vector, boundary, structure, cat

TRAIN_SHA = "260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840"
SCRIPTS = ["Greek", "Arabic", "Chinese", "Latin"]


def passages(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != TRAIN_SHA:
            raise ValueError("Requires the original Task 2 training file")
    raw = path.read_bytes()
    offsets = [m.start() for m in re.finditer(rb'\{\s*"id"', raw)] + [raw.rfind(b"]")]
    mask = (HERE / "development.mask").read_text(encoding="ascii").strip()
    assert len(offsets) == len(mask) + 1 and set(mask) == {"0", "1"}
    seen = set()
    for i, keep in enumerate(mask):
        if keep == "0":
            continue
        row = json.loads(raw[offsets[i] : offsets[i + 1]].strip().rstrip(b","))
        for kind in ("HWT", "LGT"):
            text = row[kind]
            digest = hashlib.sha256(text.encode()).digest()
            if digest not in seen:
                seen.add(digest)
                yield text, kind


def summarize(path):
    data = defaultdict(list)
    for text, kind in passages(path):
        s = canonical(text)
        lang = route(s)
        plain = tidy(s)
        data[SCRIPTS[lang], kind].append(
            {
                "letters_or_symbols": len("".join(text.split())),
                "word_boundaries": len(text.split()) - 1,
                "has_line_break": int("\n" in s),
                "canonicalization_changed_text": int(text != s),
                "punctuation": sum(cat(ch) == "P" for ch in text),
                "boundary": boundary(plain, lang),
                "layout": structure(plain),
                "line": vector(s),
            }
        )
    result = {}
    for (script, kind), rows in sorted(data.items()):
        stats = {"count": len(rows)}
        for name in rows[0]:
            x = np.asarray([r[name] for r in rows], dtype=float)
            assert np.isfinite(x).all()
            stats[name] = {
                "nonzero": np.count_nonzero(x, axis=0).tolist(),
                "min": x.min(axis=0).tolist(),
                "max": x.max(axis=0).tolist(),
            }
        result[script + "/" + kind] = stats
    assert sum(r["count"] for r in result.values()) == 21600
    return result


if __name__ == "__main__":
    report = summarize(Path(sys.argv[1]))
    print(json.dumps(report, indent=2, allow_nan=False))
