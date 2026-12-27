"""Offline membership check for the organizer's development logs."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from training_evidence import passages
from verify import require, digest


def fingerprint(text):
    return sha256(text.encode("utf-8")).hexdigest()


def check(training, calls):
    manifest = json.loads((HERE.parent / "checks/submission.json").read_bytes())
    require(digest(HERE.parent / "development.mask") == manifest["sha256"]["development.mask"],
            "Unexpected mask")
    views = [{} for _ in range(5)]
    truth = {}
    for text, label in passages(training):
        truth[fingerprint(text)] = {"HWT": "H", "LGT": "M"}[label]
        compact = "".join(text.split())
        unpunctuated = "".join(c for c in compact if not unicodedata.category(c).startswith("P"))
        for pool, value in zip(views, (text, " ".join(text.split()), compact, unpunctuated,
                                      unicodedata.normalize("NFC", text))):
            pool[fingerprint(value)] = value
    require(len(truth) == 21600, "Development size")
    log = json.loads(calls.read_bytes())
    require(log["fixed"] == dict(model="gpt-6.3-astra", store=False, tools=[],
                                 service_tier="default", reasoning={"effort": "low"},
                                 max_output_tokens=768), "Unexpected settings")
    observed = []
    examples = 0
    for series, arm, status, n, m, view, key, template, demo, code, expected in log["records"]:
        require(1 <= arm <= 10 and view == (0, 1, 0, 0, 2, 3, 2, 2, 0, 4)[arm - 1],
                "Unknown input transformation")
        require(key in views[view], "Input outside development data")
        instruction = log["templates"][template]
        labels = re.findall(r"\[([HM])\]\n\{EXAMPLE\}\n\[End of example\]", instruction)
        require(len(labels) == len(demo) == (4 if arm in (3, 4) else 0), "Invalid example count")
        for label, example in zip(labels, demo):
            require(truth.get(example) == label, "Example missing or label differs")
            instruction = instruction.replace("{EXAMPLE}", views[0][example], 1)
            examples += 1
        request = dict(log["fixed"], instructions=instruction, input=views[view][key])
        serialized = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        require(fingerprint(serialized) == expected, "Canonical request differs")
        require(re.fullmatch(r"[HM][012][01234]" if series == 6 else r"[HM][012]", code),
                "Response format")
        observed.append((series, arm, status, n, m))
    with (HERE / "requests.csv").open(newline="", encoding="ascii") as f:
        public = [tuple(map(int, row)) for row in list(csv.reader(f))[1:]]
    require(len(public) == 2654 and sorted(observed) == public and examples == 1272,
            "Call counts or metadata differ")
    print("Verified 2,654 reconstructed requests and 1,272 labeled example occurrences.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("calls", type=Path)
    args = parser.parse_args()
    check(args.training, args.calls)
