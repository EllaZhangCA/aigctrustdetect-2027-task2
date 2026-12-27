"""A synchronous detector and a streaming JSON driver for the official Task 2 file."""

from pathlib import Path
import os, sys, json, hashlib, subprocess, argparse

W = Path(__file__).resolve().parent
Z = W / "weights"
sys.path.insert(0, str(W))
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np
import joblib
import passage as b
from review import Review


class Detector:
    def __init__(self):
        self.v = b.Judge(joblib.load(Z / "full23.joblib"))
        self.review = Review(Z)
        self.child = subprocess.Popen(
            [
                os.environ["GPU_PYTHON"],
                "-s",
                "-B",
                "-X",
                "utf8",
                "-u",
                W / "networks.py",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        while True:
            line = self.child.stdout.readline()
            if not line:
                raise RuntimeError("single worker startup failure")
            if line.strip() == b"READY":
                break

    def send(self, text, route, prior):
        self.child.stdin.write(
            (json.dumps([text, int(route), int(prior)]) + "\n").encode("ascii")
        )
        self.child.stdin.flush()
        z = self.child.stdout.readline()
        if not z:
            raise RuntimeError("single worker failed")
        values, proposed = json.loads(z)
        scores = np.asarray(values, dtype=float)
        assert np.isfinite(scores).all()
        assert type(proposed) is int and proposed in (0, 1)
        assert scores.shape == (5, 4 if route == 1 else 2)
        if route != 1:
            scores = np.column_stack([scores, np.zeros((5, 2))])
        return scores[:, [0, 2]], scores[:, [1, 3]], proposed

    def predict_one(self, text):
        if type(text) != str or not text.strip():
            raise ValueError("one nonempty passage")
        try:
            l = b.route(b.canonical(text))
            st = b.replay([text], l, self.v.lin, self.v.heads[l])[0].astype(int)
            assert self.v(text) == st[2]
            u, v, proposed = self.send(text, l, st[2])
            previous = self.review.decide(text, l, st, u, v)
            return int(previous if previous != st[2] else proposed)
        finally:
            b.letter.cache_clear()
            b.cat.cache_clear()

    def close(self):
        self.child.stdin.close()
        if self.child.wait(timeout=200):
            raise RuntimeError("worker exit failure")


def records(F):
    decoder = json.JSONDecoder()
    with F.open(encoding="utf-8-sig") as f:
        s = f.read(8192).lstrip()
        assert s.startswith("[")
        s = s[1:]
        while True:
            s = s.lstrip()
            while not s:
                s = f.read(8192).lstrip()
                if not s and f.tell() == F.stat().st_size:
                    raise ValueError("missing end")
            if s.startswith("]"):
                assert not (s[1:] + f.read()).strip()
                return
            if s.startswith(","):
                s = s[1:].lstrip()
            while True:
                try:
                    row, n = decoder.raw_decode(s)
                    break
                except json.JSONDecodeError:
                    z = f.read(8192)
                    if not z:
                        raise
                    s = (s + z).lstrip()
            s = s[n:]
            assert type(row["id"]) == str and type(row["text"]) == str
            yield row
            del row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    weights = json.loads((W / "weights.json").read_bytes())
    assert len(weights) == 40
    for name, digest in weights.items():
        assert Path(name).name == name
        with (Z / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
    model = Detector()
    try:
        with args.output.open("x", encoding="utf8", newline="") as f:
            f.write("[")
            for i, row in enumerate(records(args.input)):
                label = model.predict_one(row["text"])
                assert type(label) is int and label in (0, 1)
                if i:
                    f.write(",")
                f.write(
                    json.dumps(
                        dict(id=row["id"], label=label),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                del row, label
            f.write("]")
    finally:
        model.close()
    with args.output.open("rb") as f:
        print("Prediction SHA-256", hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
