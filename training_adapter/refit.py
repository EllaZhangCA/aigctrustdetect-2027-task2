"""Extract training states and refit the ten final adapters for one backbone."""

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import re
import sys

TRAIN_SHA = "260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840"
GENERAL_SHA = "7892b6e5a956ae5edf2cec73c02691006bb12c0e6a8b483c6049f9bf4d809641"
WORD_SHA = "26b45ae67d4ab60cbd3e7954e6a0226754149b33758ae90bb5a4c4501fc2505a"
PLAN_SHA = "372c8f073e58ad2f4c08551e11b6bf232f018fa40167ce63d0548cd21cce9d5f"


def passages(path, root):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != TRAIN_SHA:
            raise ValueError("Requires the original Task 2 training file")
    raw = path.read_bytes()
    offsets = [m.start() for m in re.finditer(rb'\{\s*"id"', raw)] + [raw.rfind(b"]")]
    mask = (root / "development.mask").read_text(encoding="ascii").strip()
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


def prepare(path, root):
    with (root / "development.csv").open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 21600
    texts = []
    words = []
    groups = {}
    counts = {}
    for (text, kind), row in zip(passages(path, root), data, strict=True):
        y, h, g, f = (int(row[k]) for k in ("y", "lang", "group", "fold"))
        assert y == int(kind == "LGT") and h in range(4) and f in range(5)
        assert groups.setdefault(g, f) == f
        counts[h, y] = counts.get((h, y), 0) + 1
        texts.append("".join(text.split()))
        if h == 1:
            words.append(" ".join(text.split()))
    assert len(groups) == 3597 and len(words) == 5400
    assert all(
        counts[h, y] == (900 if y == 0 else 4500) for h in range(4) for y in range(2)
    )
    assert (
        hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        == GENERAL_SHA
    )
    assert (
        hashlib.sha256(json.dumps(words, ensure_ascii=False).encode()).hexdigest()
        == WORD_SHA
    )
    plan = bytes(int(row[key]) for row in data for key in ("fold", "lang", "y"))
    assert hashlib.sha256(plan).hexdigest() == PLAN_SHA
    return data, texts, words


def extract(net, k, seq):
    from networks import np, torch, jobs, take, check

    sizes = np.array([len(s) for s in seq])
    assert sizes.min() > 0 and max(map(max, seq)) < 151643
    ids = np.concatenate(seq).astype("int32")
    offset = np.r_[0, sizes.cumsum()]
    w = jobs(ids, offset)
    total = len(w)
    m = net
    out = np.empty((len(seq), 12, m.config.hidden_size), dtype="uint16")
    cap = 8192 if k == 4 else 6144
    qa = {}
    i = tokens = 0
    while i < total:
        width = (w[i][3] - w[i][2] + 31) // 32 * 32
        bs = min(32, max(1, cap // width))
        batch = [
            item
            for item in w[i : i + bs]
            if (item[3] - item[2] + 31) // 32 * 32 == width
        ]
        seq = [ids[b:e] for _, _, b, e, _ in batch]
        want = [q for *_, q in batch]
        try:
            values = take(m, seq, want, width, bs)
        except torch.cuda.OutOfMemoryError:
            if cap <= 1024:
                raise
            cap = max(1024, cap // 2)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        if str(width) not in qa and len(seq) > 1:
            v = take(m, [seq[-1]], [want[-1]], width, bs)
            h = values[-len(v) :]
            rev = take(m, seq[::-1], want[::-1], width, bs)[: len(v)]
            qa[str(width)] = dict(
                bs=bs, solo=int(np.sum(v != h)), reverse=int(np.sum(rev != h))
            )
            print("singleton", width, qa[str(width)], flush=True)
            assert np.array_equal(v, h) and np.array_equal(rev, h)
        pos = 0
        for r, slot, b, e, _ in batch:
            out[r, slot] = values[pos : pos + len(slot)]
            pos += len(slot)
            tokens += int(e - b)
        i += len(batch)
        check()

    return out


def run(root, k, outdir, data, texts, words):
    sys.path.insert(0, str(root))
    import networks as nw
    from networks import torch, np, Tokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from objective import fit, continue_rl, scores

    nw.start()
    assert (
        nw.sha(nw.BASE / "tokenizer.json")
        == nw.get(root / "base_files.json")["four"]["tokenizer.json"]
    )
    tok = Tokenizer.from_file(str(nw.BASE / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    outdir.mkdir(exist_ok=False, parents=True)
    d = {
        k: np.asarray([int(row[k]) for row in data])
        for k in ("y", "lang", "fold", "group")
    }
    with torch.no_grad():
        net = (nw.model4() if k == 4 else nw.model14()).eval().requires_grad_(False)
        layer = net.layers[-1]
        base = {
            n: getattr(layer.mlp, n + "_proj").weight.detach().cpu()
            for n in ("gate", "up", "down")
        }
        base.update(
            pre=layer.post_attention_layernorm.weight.detach().cpu(),
            post=net.norm.weight.detach().cpu(),
            eps=float(net.config.rms_norm_eps),
        )

        def encode(model, strings):
            return extract(
                model, k, [tok.encode(s, add_special_tokens=False).ids for s in strings]
            )

        raw = encode(net, texts)
        ar = encode(net, words)
        del net, layer
    for variant, states in (("general", raw), ("word", ar)):
        folder = outdir / variant
        folder.mkdir()
        np.save(folder / f"features{k}.npy", states, allow_pickle=False)
    gc.collect()
    torch.cuda.empty_cache()
    base = {name: x.cuda() if torch.is_tensor(x) else x for name, x in base.items()}
    y = torch.tensor(d["y"], device="cuda", dtype=torch.float32)
    raw = torch.from_numpy(raw).view(nw.BF).cuda()
    wordraw = torch.zeros_like(raw)
    wordraw[torch.as_tensor(np.flatnonzero(d["lang"] == 1), device="cuda")] = (
        torch.from_numpy(ar).view(nw.BF).cuda()
    )
    assert bool(torch.isfinite(raw).all()) and bool(torch.isfinite(wordraw).all())
    records = []
    for b in range(5):
        for variant in ("general", "word"):
            f = d["fold"]
            mask = np.ones(len(f), bool) if variant == "general" else d["lang"] == 1
            tr = np.flatnonzero(mask & (f != b))
            ev = np.flatnonzero(mask & (f == b))
            assert not set(d["group"][tr]) & set(d["group"][ev])
            seed = 261223 + 100 * k + 50 + b
            x = raw if variant == "general" else wordraw
            parent, loss = fit(base, x, y, tr, seed)
            model, diff = continue_rl(base, parent, x, y, tr, seed + 270000)
            score = scores(model, x, ev)
            sel = np.random.default_rng(seed).choice(len(ev), 12, replace=False)
            assert np.array_equal(score[sel], scores(model, x, ev[sel], 1))
            assert np.array_equal(score[sel], scores(model, x, ev[sel[::-1]])[::-1])
            dest = outdir / f"{variant}{k}_fold5{b}.pt"
            np.savez(dest.with_suffix(".npz"), train=tr, ix=ev, score=score)
            info = dict(
                k=k,
                variant=variant,
                fold=b,
                seed=seed,
                train=len(tr),
                held=len(ev),
                losses=loss,
                update_norms=diff,
            )
            with dest.open("xb") as stream:
                torch.save(
                    dict(
                        sig=info, supervised=parent.state_dict(), RL=model.state_dict()
                    ),
                    stream,
                )
            model.load_state_dict(
                torch.load(dest, map_location="cpu", weights_only=True)["RL"]
            )
            assert np.array_equal(score[sel], scores(model, x, ev[sel]))
            records.append(dict(**info, sha256=nw.sha(dest)))
            print(json.dumps(records[-1], allow_nan=False), flush=True)
            del parent, model
    (outdir / "fit.json").write_text(
        json.dumps(records, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--size", type=int, choices=[4, 14])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.size is None) != (args.out is None):
        parser.error("Use --size with --out")
    data, texts, words = prepare(args.training, args.source.resolve())
    print("Verified development partition and normalized training input order.")
    if args.size is not None:
        run(args.source.resolve(), args.size, args.out, data, texts, words)
