"""Supervised fitting and the macro-F1 continuation for the final projection adapters."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from networks import check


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


def fit(w, x, y, rows, seed, epochs=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Adapt(w)
    optim = torch.optim.AdamW(
        [
            {
                "params": [
                    p for n, p in net.named_parameters() if not n.startswith("head.")
                ]
            },
            {"params": net.head.parameters()},
        ],
        weight_decay=0.01,
        fused=True,
    )
    assert int(y[rows].sum()) * 6 == 5 * len(rows)
    n = epochs * math.ceil(len(rows) / 96)
    step = 0
    losses = []
    for epoch in range(epochs):
        order = rng.permutation(rows)
        agg = torch.zeros((), device="cuda")
        for j in range(0, len(order), 96):
            b = torch.as_tensor(order[j : j + 96], device="cuda")
            gold = y[b]
            scale = min(
                1.0,
                (step + 1) / max(1, n * 0.05),
                0.15 + 0.85 * (n - step) / (0.95 * n),
            )
            for g, lr in zip(optim.param_groups, [2e-4, 3e-4]):
                g["lr"] = scale * lr
            optim.zero_grad(set_to_none=True)
            s = net(x[b])
            loss = (F.softplus(s * (1 - 2 * gold)) * (3.0 - 2.4 * gold)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optim.step()
            step += 1
            agg += loss.detach() * len(b)
            check()
        losses.append(float(agg / len(rows)))
    assert (
        all(float(z.B.norm()) > 0 for z in [net.gate, net.up, net.down])
        and np.isfinite(losses).all()
    )
    return net.eval(), losses


@torch.inference_mode()
def scores(net, x, q, bs=192):
    parts = []
    for i in range(0, len(q), bs):
        ids = q[i : i + bs]
        v = x[torch.as_tensor(ids, device="cuda")]
        if len(ids) < 192:
            v = F.pad(v, (0, 0, 0, 0, 0, 192 - len(ids)))
        parts.append(net(v)[: len(ids)])
    values = torch.cat(parts).cpu().numpy()
    assert np.isfinite(values).all()
    return values


def binary_advantage(p, y, u):
    # Add either label back to peer predictions. Difference in macro-F1, scaled by batch size.
    a = (u < p[None, :]).float()
    tp = a * y
    tn = (1 - a) * (1 - y)
    pred = a.sum(1, keepdim=True) - a
    hp = tp.sum(1, keepdim=True) - tp
    hn = tn.sum(1, keepdim=True) - tn
    n = len(y)
    den = y.sum() + pred
    f1 = (hp + y) / (den + 1).clamp(min=1) + hn / (2 * n - den - 1).clamp(min=1)
    f0 = hp / den.clamp(min=1) + (hn + 1 - y) / (2 * n - den).clamp(min=1)
    return n * (f1 - f0).mean(0)


def continue_rl(base, trained, x, y, tr, seed):
    torch.manual_seed(seed)
    model = Adapt(base).eval()
    model.load_state_dict(trained.state_dict())
    anchor = torch.zeros(len(y), device="cuda")
    anchor[torch.as_tensor(tr, device="cuda")] = torch.as_tensor(
        scores(model, x, tr), device="cuda"
    )
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    v for n, v in model.named_parameters() if not n.startswith("head.")
                ],
                lr=2e-5,
            ),
            dict(params=model.head.parameters(), lr=3e-5),
        ],
        weight_decay=0.01,
        fused=True,
    )
    order = np.random.default_rng(seed).permutation(tr)
    for i in range(0, len(order), 96):
        j = torch.as_tensor(order[i : i + 96], device="cuda")
        gt = y[j]
        z = model(x[j])
        p = z.sigmoid()
        kl = p * (z - anchor[j]) - F.softplus(z) + F.softplus(anchor[j])
        adv = binary_advantage(p.detach(), gt, torch.rand(4, len(gt), device="cuda"))
        opt.zero_grad(set_to_none=True)
        (-p * adv + 0.25 * kl).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        check()
    delta = {
        n: float((v - trained.state_dict()[n]).norm())
        for n, v in model.state_dict().items()
    }
    assert min(delta.values()) > 0
    return model, delta
