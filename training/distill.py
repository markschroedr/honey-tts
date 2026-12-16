"""Honey TTS: PyTorch flow estimator and guided solver for teacher and student."""

import json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

PREFIX = "feat_decoder.estimator."
N_STEPS = 16


# --------------------------------------------------------------------------- network


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.weight


class Block(nn.Module):
    def __init__(self, h, inter, heads, kv, hd, eps):
        super().__init__()
        self.heads, self.kv, self.hd = heads, kv, hd
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(h, heads * hd, bias=False)
        self.self_attn.k_proj = nn.Linear(h, kv * hd, bias=False)
        self.self_attn.v_proj = nn.Linear(h, kv * hd, bias=False)
        self.self_attn.o_proj = nn.Linear(heads * hd, h, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(h, inter, bias=False)
        self.mlp.up_proj = nn.Linear(h, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, h, bias=False)
        self.input_layernorm = RMSNorm(h, eps)
        self.post_attention_layernorm = RMSNorm(h, eps)

    def forward(self, x, cos, sin):
        B, L, _ = x.shape
        a = self.self_attn
        h = self.input_layernorm(x)
        q = a.q_proj(h).view(B, L, self.heads, self.hd).transpose(1, 2)
        k = a.k_proj(h).view(B, L, self.kv, self.hd).transpose(1, 2)
        v = a.v_proj(h).view(B, L, self.kv, self.hd).transpose(1, 2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        x = x + a.o_proj(o.transpose(1, 2).reshape(B, L, -1))
        h = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(
            F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
        )


def rope(x, cos, sin):
    xf = x.float()
    half = xf.shape[-1] // 2
    rot = torch.cat([-xf[..., half:], xf[..., :half]], -1)
    return (xf * cos + rot * sin).to(x.dtype)


class TimeMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class Estimator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        f, b = cfg["flow"], cfg["backbone"]
        h = self.hidden = f["hidden_size"]
        self.in_proj = nn.Linear(cfg["feat_dim"], h)
        self.cond_proj = nn.Linear(cfg["feat_dim"], h)
        self.out_proj = nn.Linear(h, cfg["feat_dim"])
        self.time_mlp, self.delta_time_mlp = TimeMLP(h), TimeMLP(h)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(
            Block(
                h,
                f["intermediate_size"],
                f["num_heads"],
                b["num_kv_heads"],
                f["head_dim"],
                b["rms_eps"],
            )
            for _ in range(f["num_layers"])
        )
        self.decoder.norm = RMSNorm(h, b["rms_eps"])
        # Caramel's RotaryTable with max_pos == orig_max_pos: short factors, scale factor 1.
        hd = f["head_dim"]
        inv = 1.0 / (b["rope_theta"] ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
        freqs = (
            np.outer(
                np.arange(64, dtype=np.float32),
                1.0 / np.array(b["rope_short_factor"], np.float32),
            )
            * inv
        )
        ang = np.concatenate([freqs, freqs], -1)
        self.register_buffer("cos", torch.tensor(np.cos(ang)), persistent=False)
        self.register_buffer("sin", torch.tensor(np.sin(ang)), persistent=False)

    def sin_emb(self, val):  # val: (N,) float tensor
        half = self.hidden // 2
        freq = torch.exp(
            torch.arange(half, device=val.device, dtype=torch.float32)
            * -(math.log(10000.0) / (half - 1))
        )
        ang = 1000.0 * val.float()[:, None] * freq[None]
        return torch.cat([torch.sin(ang), torch.cos(ang)], -1)

    def t_emb(self, t, dt):  # (N,), (N,) -> (N, 1, h)
        dt_ = self.delta_time_mlp(self.sin_emb(dt).to(self.in_proj.weight.dtype))
        return (self.time_mlp(self.sin_emb(t).to(self.in_proj.weight.dtype)) + dt_)[
            :, None, :
        ]

    def velocity(self, x, mu, temb, cond_raw):
        """x (N,4,64), mu (N,2,h) projected LM states, temb (N,1,h), cond_raw (N,4,64)."""
        seq = torch.cat([mu, temb, self.cond_proj(cond_raw), self.in_proj(x)], 1)
        L = seq.shape[1]
        cos, sin = self.cos[:L], self.sin[:L]
        for layer in self.decoder.layers:
            seq = layer(seq, cos, sin)
        return self.out_proj(self.decoder.norm(seq)[:, L - x.shape[1] :])


def load_estimator(weights: Path, device):
    cfg = json.loads((weights / "config.json").read_text())
    est = Estimator(cfg)
    sd = {
        k[len(PREFIX) :]: v
        for k, v in load_file(str(weights / "model.safetensors")).items()
        if k.startswith(PREFIX)
    }
    est.load_state_dict(sd, strict=True)
    return est.to(device), cfg


# --------------------------------------------------------------------------- teacher / student


def schedule(n=N_STEPS, lo=1.25, hi=1.80):
    t = np.linspace(1.0, 0.0, n + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n - zero):
        u = i / max(1, n - zero - 1)
        u = (1.0 - math.cos(math.pi * u)) / 2.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, np.float32), zero


T_SPAN, W, ZERO = schedule()


@torch.no_grad()
def teacher_traj(est, noise, mu, cond):
    """Return teacher states at t_span[ZERO..N] (list, first is the noise)."""
    N = noise.shape[0]
    both_mu = torch.cat([mu, torch.zeros_like(mu)], 0)
    both_cond = torch.cat([cond, cond], 0)
    zeros = torch.zeros(2 * N, device=noise.device)
    x, states = noise, [noise]
    for j in range(ZERO, N_STEPS):
        temb = est.t_emb(zeros + float(T_SPAN[j]), zeros)
        v = est.velocity(torch.cat([x, x], 0), both_mu, temb, both_cond)
        pos, neg = v[:N], v[N:]
        pf, nf = pos.float().reshape(N, -1), neg.float().reshape(N, -1)
        st = (pf * nf).sum(1, keepdim=True) / ((nf * nf).sum(1, keepdim=True) + 1e-8)
        base = neg * st.view(N, 1, 1).to(pos.dtype)
        guided = base + (float(W[j]) * (pos - base).float()).to(pos.dtype)
        x = x - float(T_SPAN[j] - T_SPAN[j + 1]) * guided
        states.append(x)
    return states


def student_points(k):
    """Teacher indices (into states list) the student jumps between: k segments over 15 teacher steps."""
    n = N_STEPS - ZERO
    return [round(i * n / k) for i in range(k + 1)]


def student_step(est, x, mu, cond, ia, ib):
    ta, tb = float(T_SPAN[ZERO + ia]), float(T_SPAN[ZERO + ib])
    N = x.shape[0]
    temb = est.t_emb(
        torch.full((2 * N,), ta, device=x.device),
        torch.full((2 * N,), ta - tb, device=x.device),
    )
    v = est.velocity(
        torch.cat([x, x], 0),
        torch.cat([mu, torch.zeros_like(mu)], 0),
        temb,
        torch.cat([cond, cond], 0),
    )
    pos, neg = v[:N], v[N:]
    pf, nf = pos.float().reshape(N, -1), neg.float().reshape(N, -1)
    st = (
        (pf * nf).sum(1, keepdim=True) / ((nf * nf).sum(1, keepdim=True) + 1e-8)
    ).view(N, 1, 1)
    base = neg.float() * st
    return x - (ta - tb) * (base + float(W[ZERO + ia]) * (pos.float() - base))


def student_sample(est, noise, mu, cond, k):
    pts = student_points(k)
    x = noise
    for a, b in zip(pts[:-1], pts[1:]):
        x = student_step(est, x, mu, cond, a, b)
    return x
