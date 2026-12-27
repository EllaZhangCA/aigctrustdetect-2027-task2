"""Audit the Arabic and Chinese review features on original development passages."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import prosody
from passage import boundary, canonical, route
from review import feat, lay, norm, pure, sentence
from training_evidence import passages, SCRIPTS


MASK_SHA = "6a2e91c17d60aea93e9d3d1338bd4c85d4294d69a838a085d352b292da294bbb"
WIDTHS = {
    "shape": 5,
    "boundary": 23,
    "body_boundary": 23,
    "line": 118,
    "word": 175,
    "meter": 221,
    "layout": 44,
    "sentence": 1,
}


def features(text, script):
    normalized = norm(text, script)
    body = pure(text, script)
    lines = sum(bool(row.strip()) for row in text.splitlines())
    result = {
        "shape": [len(normalized), len(body), lines, int(text != normalized), int(lines >= 3)],
        "boundary": boundary(normalized, script),
        "line": lay(text),
    }
    if script == 1:
        result["word"], result["meter"] = prosody.content(text)
        result["layout"] = prosody.layout(text)
    elif script == 2:
        result["body_boundary"] = boundary(body, script)
        result["layout"] = feat(text)
        result["sentence"] = [int(sentence(text))]
    else:
        raise ValueError("Expected Arabic or Chinese")
    return result


def stats(rows, width):
    values = np.asarray(rows, dtype=np.float64)
    if values.shape != (len(rows), width) or not np.isfinite(values).all():
        raise ValueError("Unexpected feature shape or nonfinite values")
    return {
        "count": len(rows),
        "dimensions": width,
        "nonzero": np.count_nonzero(values, axis=0).tolist(),
        "minimum": values.min(axis=0).tolist(),
        "maximum": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
    }


def summarize(path):
    mask = (HERE / "development.mask").read_bytes()
    if hashlib.sha256(mask).hexdigest() != MASK_SHA:
        raise ValueError("Unexpected development mask")
    expected = {
        (script, label): count
        for script in range(4)
        for label, count in (("HWT", 900), ("LGT", 4500))
    }
    seen = Counter()
    data = defaultdict(lambda: defaultdict(list))
    for text, label in passages(path):
        script = route(canonical(text))
        seen[script, label] += 1
        if script in (1, 2):
            group = data[SCRIPTS[script] + "/" + label]
            for key, value in features(text, script).items():
                group[key].append(value)
    if seen != expected:
        raise ValueError("Unexpected counts by script and class")
    report = {}
    for group, columns in sorted(data.items()):
        report[group] = {}
        for key, rows in columns.items():
            width = 21 if key == "layout" and group.startswith("Chinese/") else WIDTHS[key]
            report[group][key] = stats(rows, width)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="Unmodified official Task 2 training file")
    parser.add_argument("--out", type=Path, help="Write a new JSON file instead of stdout")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions enabled for the training reader")
    result = json.dumps(summarize(args.train), indent=2, allow_nan=False)
    if args.out is None:
        print(result)
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")


if __name__ == "__main__":
    main()
