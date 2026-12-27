"""Frozen Qwen backbones and final-layer adapters."""

from contextlib import redirect_stdout
from pathlib import Path
import os, sys, subprocess, datetime, gc, math, json, hashlib, time

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
):
    os.environ[key] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
D = Path(__file__).resolve().parent
Z = D / "weights"
sys.path.insert(0, str(D))
from action import Readout

BASE = Path(os.environ["QWEN4_DIR"])
Q14 = Path(os.environ["QWEN14_FILE"])
import numpy as np
import psutil
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

BF = torch.bfloat16
SLOTS = 12
SEED = 261223
limit = 0.0


def stamp():
    return datetime.datetime.now().isoformat(timespec="seconds")


def check(force=False):
    global limit
    if not force and time.monotonic() < limit:
        return
    while True:
        if (D / "STOP").exists():
            raise RuntimeError("Safe stop at batch boundary")
        st = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            .decode()
            .splitlines()[0]
        )
        t, free, util = map(float, st.split(","))
        if t < 81:
            break
        time.sleep(3)
    limit = time.monotonic() + 2
    return t, free, util


def start():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    t, free, _ = check(True)
    total = torch.cuda.get_device_properties(0).total_memory
    cap = min(total - 1600 * 2**20, (free - 1700) * 2**20)
    if cap < 11 * 2**30:
        raise RuntimeError("insufficient idle GPU")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    print(
        "GPU", torch.cuda.get_device_name(), round(cap / 2**30, 2), stamp(), flush=True
    )


def q8(t):
    assert t.tensor_type.name == "Q8_0"
    a = (
        torch.from_numpy(np.array(t.data, copy=True))
        .cuda()
        .view(torch.uint8)
        .view(-1, 34)
    )
    return (
        (a[:, 2:].view(torch.int8).float() * a[:, :2].view(torch.float16).float())
        .to(BF)
        .reshape(int(t.shape[1]), int(t.shape[0]))
    )


class Low(nn.Module):
    def __init__(self, w):
        super().__init__()
        import bitsandbytes.functional as bf

        self.bf = bf
        self.q, self.state = bf.quantize_4bit(
            w, blocksize=64, compress_statistics=True, quant_type="nf4"
        )
        assert self.state.nested

    def forward(self, x):
        return F.linear(x, self.bf.dequantize_4bit(self.q, self.state))


def dense(w):
    a = nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
    a.weight = nn.Parameter(w, requires_grad=False)
    return a


def model14():
    import gguf

    assert (
        sha(Q14) == "a0dfe649137410b7d82f06a209240508e218f32f5b6fd81b69d6932160cfcd9d"
    )
    rd = gguf.GGUFReader(str(Q14))

    def val(x):
        return rd.fields["qwen3." + x].contents()

    h = val("embedding_length")
    n = val("block_count")
    cfg = Qwen3Config(
        vocab_size=151936,
        hidden_size=h,
        num_hidden_layers=n,
        intermediate_size=val("feed_forward_length"),
        num_attention_heads=val("attention.head_count"),
        num_key_value_heads=val("attention.head_count_kv"),
        head_dim=val("attention.key_length"),
        rms_norm_eps=val("attention.layer_norm_rms_epsilon"),
        max_position_embeddings=val("context_length"),
        rope_theta=val("rope.freq_base"),
        use_cache=False,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        attention_bias=False,
    )
    cfg._attn_implementation = "sdpa"
    assert (h, n, cfg.head_dim) == (5120, 40, 128)
    z = {t.name: t for t in rd.tensors}
    assert len(z) == 443
    # Verify identical tokenizer entries on the public GGUF and the shared original tokenizer.
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    vocab = rd.fields["tokenizer.ggml.tokens"]
    sample = [0, 1, 500, 8750, 14299, 149999, 151642]
    for i in sample:
        assert bytes(vocab.parts[vocab.data[i]]).decode("utf-8") == tok.id_to_token(
            i
        ), i
    a = nn.Module()
    a.config = cfg
    e = z["token_embd.weight"]
    assert e.tensor_type.name == "Q8_0" and tuple(e.shape) == (h, 151936)
    emb = torch.empty((151936, h // 32 * 34), dtype=torch.uint8, device="cuda")
    for j in range(0, len(emb), 4096):
        emb[j : j + 4096].copy_(
            torch.from_numpy(np.array(e.data[j : j + 4096], copy=True))
        )

    def lookup(ids):
        w = emb.index_select(0, ids.flatten()).reshape(-1, 34)
        return (
            (w[:, 2:].view(torch.int8).float() * w[:, :2].view(torch.float16).float())
            .to(BF)
            .view(*ids.shape, h)
        )

    a.embed_tokens = lookup
    a.layers = nn.ModuleList()
    a.rotary_emb = Qwen3RotaryEmbedding(cfg, device="cuda")

    def norm(p, t):
        assert t.tensor_type.name == "F32"
        p.weight = nn.Parameter(
            torch.tensor(np.array(t.data), device="cuda", dtype=BF), requires_grad=False
        )

    for j in range(n):
        with torch.device("meta"):
            block = Qwen3DecoderLayer(cfg, j)
        for src, dst in {
            "attn_norm": "input_layernorm",
            "ffn_norm": "post_attention_layernorm",
            "attn_k_norm": "self_attn.k_norm",
            "attn_q_norm": "self_attn.q_norm",
        }.items():
            norm(block.get_submodule(dst), z[f"blk.{j}.{src}.weight"])
        for src, dst in {
            "attn_k": "self_attn.k_proj",
            "attn_q": "self_attn.q_proj",
            "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.o_proj",
            "ffn_down": "mlp.down_proj",
            "ffn_up": "mlp.up_proj",
            "ffn_gate": "mlp.gate_proj",
        }.items():
            mod, attr = dst.split(".")
            w = q8(z[f"blk.{j}.{src}.weight"])
            assert w.shape == block.get_submodule(dst).weight.shape
            setattr(
                block.get_submodule(mod),
                attr,
                dense(w) if j == n - 1 and mod == "mlp" else Low(w),
            )
            del w
        a.layers.append(block)
        check()
    a.norm = Qwen3RMSNorm(h, eps=cfg.rms_norm_eps)
    norm(a.norm, z["output_norm.weight"])
    return a


def model4():
    for name, digest in get(D / "base_files.json")["four"].items():
        assert sha(BASE / name) == digest, name
    m, info = AutoModel.from_pretrained(
        BASE,
        dtype=BF,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert (
        not info["missing_keys"]
        and not info["mismatched_keys"]
        and len(m.layers) == 36
        and m.config.hidden_size == 2560
    )
    m.config.use_cache = False
    return m.cuda()


def take(m, seq, want, mx, bs):
    assert all((len(s) + 31) // 32 * 32 == mx for s in seq)
    a = np.full((bs, mx), 151643, dtype="int64")
    for j, x in enumerate(seq):
        a[j, : len(x)] = x
    h = m.embed_tokens(torch.from_numpy(a).cuda())
    rope = m.rotary_emb(h, torch.arange(mx, device="cuda")[None, :])
    for layer in m.layers[:-1]:
        h = layer(h, position_embeddings=rope, attention_mask=None, use_cache=False)
    layer = m.layers[-1]
    h = (
        h
        + layer.self_attn(
            hidden_states=layer.input_layernorm(h),
            attention_mask=None,
            position_embeddings=rope,
            use_cache=False,
        )[0]
    )
    bi, ix = zip(*[(i, t) for i, x in enumerate(want) for t in x])
    out = h[list(bi), list(ix)]
    assert torch.isfinite(out).all()
    return out.contiguous().view(torch.uint16).cpu().numpy()


def jobs(ids, offset):
    tasks = []
    for i in range(len(offset) - 1):
        n = offset[i + 1] - offset[i]
        pts = (np.arange(1, SLOTS + 1) * n - 1) // SLOTS
        for j in range(0, n, 896):
            slots = np.flatnonzero((pts >= j) & (pts < j + 896))
            if len(slots):
                s = max(j - 128, 0)
                stop = min(n, j + 896)
                tasks.append(
                    (i, slots, offset[i] + s, offset[i] + stop, pts[slots] - s)
                )
    tasks.sort(key=lambda t: t[2] - t[3])
    return tasks


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(p):
    return json.loads(p.read_bytes())


class Projection(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w, persistent=False)
        self.A = nn.Parameter(torch.empty(16, w.shape[1], device=w.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(w.shape[0], 16, device=w.device))

    def forward(self, x):
        return F.linear(x, self.w) + F.linear(
            F.linear(F.dropout(x, 0.05, self.training), self.A.bfloat16()),
            self.B.bfloat16(),
        )


class Adapt(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.eps = w["eps"]
        self.register_buffer("pre", w["pre"], persistent=False)
        self.register_buffer("post", w["post"], persistent=False)
        self.gate = Projection(w["gate"])
        self.up = Projection(w["up"])
        self.down = Projection(w["down"])
        self.head = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(2 * len(self.pre), 1)
        ).cuda()

    def norm(self, x, w):
        h = x.float()
        return (
            w
            * (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)).bfloat16()
        )

    def forward(self, h):
        x = self.norm(h, self.pre)
        v = h + self.down(F.silu(self.gate(x)) * self.up(x))
        a = self.norm(v, self.post).float()
        pooled = torch.cat(
            [F.layer_norm(z, (a.shape[-1],)) for z in (a.mean(1), a[:, -1])], 1
        )
        return self.head(pooled).flatten()


def load(k):
    m = (model4() if k == 4 else model14()).eval().requires_grad_(False)
    layer = m.layers[-1]
    w = {n: getattr(layer.mlp, n + "_proj").weight for n in ["gate", "up", "down"]}
    w.update(
        pre=layer.post_attention_layernorm.weight,
        post=m.norm.weight,
        eps=float(m.config.rms_norm_eps),
    )
    heads = {}
    for spec in ["general", "word"]:
        heads[spec] = []
        for b in range(5):
            layer = Adapt(w)
            state = torch.load(
                Z / f"{spec}{k}_fold5{b}.pt", map_location="cpu", weights_only=True
            )
            layer.load_state_dict(state["RL"])
            heads[spec].append(layer.requires_grad_(False).eval())
    gc.collect()
    torch.cuda.empty_cache()
    print(
        k,
        "resident",
        round(torch.cuda.memory_allocated() / 2**30, 2),
        flush=True,
        file=sys.stderr,
    )
    return m, heads


@torch.inference_mode()
def one(tok, model, heads, text):
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype="int64")
    assert len(ids) and ids.max() < 151643
    slots = np.empty((SLOTS, model.config.hidden_size), dtype="uint16")
    for _, where, i, j, pts in jobs(ids, np.array([0, len(ids)])):
        slots[where] = take(model, [ids[i:j]], [pts], (j - i + 31) // 32 * 32, 1)
        check()
    x = torch.from_numpy(slots).view(BF).unsqueeze(0).cuda()
    assert x.size(0) == 1
    result = torch.stack([h(x)[0] for h in heads]).cpu().numpy()
    assert np.isfinite(result).all()
    return result, slots


def decide(models, read, tok, doc, r, prior):
    if (
        type(doc) is not str
        or not doc.strip()
        or type(r) is not int
        or r not in range(4)
        or type(prior) is not int
        or prior not in (0, 1)
    ):
        raise ValueError("Invalid passage, route or prior")
    views = [("general", "".join(doc.split()))]
    if r == 1:
        views.append(("word", " ".join(doc.split())))
    scores, slots = zip(
        *(
            one(tok, models[k][0], models[k][1][key], text)
            for key, text in views
            for k in (4, 14)
        )
    )
    x = np.column_stack(scores)
    # The parent retains an earlier override, if any.
    vote = read(r, prior, prior, x, slots)
    return x.tolist(), vote


def serve():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    with redirect_stdout(sys.stderr):
        start()
        assert (
            sha(BASE / "tokenizer.json")
            == get(D / "base_files.json")["four"]["tokenizer.json"]
        )
        tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()
        read = Readout(Z)
        models = {k: load(k) for k in (14, 4)}
    print("READY", flush=True)
    for line in sys.stdin.buffer:
        request = json.loads(line)
        if type(request) is not list or len(request) != 3:
            raise ValueError("Expected [text, route, prior]")
        with redirect_stdout(sys.stderr):
            answer = decide(models, read, tok, *request)
        print(json.dumps(answer, allow_nan=False), flush=True)
        del request, answer, line


if __name__ == "__main__":
    serve()
