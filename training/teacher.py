"""Caramel acoustic teacher for batched CUDA rollouts. No tokenizer, audio synthesis or scoring on the GPU host."""

import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import distill as d

ROOT = Path("teacher")
OUT = Path("trajectories")
BF = torch.bfloat16
DEVICE = "cuda"
CACHE = 384


class Teacher:
    def __init__(self, batch):
        self.batch = batch
        self.cfg = json.loads((ROOT / "config.json").read_text())
        self.voices = {
            k: v.to(DEVICE, BF)
            for k, v in d.load_file(ROOT / "voices.safetensors").items()
        }
        weights = d.load_file(ROOT / "model.safetensors")
        self.flow = d.Estimator(self.cfg)
        self.flow.load_state_dict(
            {
                k[len(d.PREFIX) :]: weights.pop(k)
                for k in list(weights)
                if k.startswith(d.PREFIX)
            }
        )
        self.flow.to(DEVICE, BF).eval()
        for k in list(weights):
            if k.endswith("q_proj.weight"):
                stem = k[: -len("q_proj.weight")]
                weights[stem + "qkv.weight"] = torch.cat(
                    [weights.pop(stem + x + "_proj.weight") for x in ("q", "k", "v")]
                )
            if k.endswith("gate_proj.weight"):
                stem = k[: -len("gate_proj.weight")]
                weights[stem + "gate_up.weight"] = torch.cat(
                    [weights.pop(stem + x + "_proj.weight") for x in ("gate", "up")]
                )
        self.w = {k: v.to(DEVICE, BF) for k, v in weights.items()}
        b = self.cfg["backbone"]
        self.depth = {
            "base_lm": b["num_layers"],
            "residual_lm": b["residual_layers"],
            "feat_encoder.encoder": self.cfg["encoder"]["num_layers"],
        }
        hd = b["head_dim"]
        inv = 1.0 / (b["rope_theta"] ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
        freqs = (
            np.outer(
                np.arange(CACHE, dtype=np.float32),
                1.0 / np.array(b["rope_short_factor"], np.float32),
            )
            * inv
        )
        ang = np.concatenate([freqs, freqs], -1)
        self.cos, self.sin = [
            torch.as_tensor(f(ang), device=DEVICE) for f in (np.cos, np.sin)
        ]
        self.kv = {
            s: torch.zeros(
                (self.depth[s], 2, batch, 2, CACHE, hd), device=DEVICE, dtype=BF
            )
            for s in ("base_lm", "residual_lm")
        }
        self.index = torch.arange(CACHE, device=DEVICE)
        self.pos = torch.zeros(1, device=DEVICE, dtype=torch.long)
        self.shift = torch.zeros(batch, device=DEVICE, dtype=torch.long)
        self.valid = torch.zeros((batch, CACHE), device=DEVICE, dtype=torch.bool)
        self.cond = torch.zeros(batch, 4, 64, device=DEVICE, dtype=BF)
        self.noise = torch.empty_like(self.cond)
        self.lm = torch.empty(batch, 1, 2048, device=DEVICE, dtype=BF)
        self.res = torch.empty_like(self.lm)

    def linear(self, name, x):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def norm(self, name, x):
        return F.rms_norm(x, (x.size(-1),), self.w[name + ".weight"], eps=1e-5)

    def stack(self, name, x, positions, mask=None, prefix=None):
        b, l, _ = x.shape
        if name != "residual_lm":
            c, s = self.cos[positions].unsqueeze(1), self.sin[positions].unsqueeze(1)
        for i in range(self.depth[name]):
            path = f"{name}.layers.{i}."
            h = self.norm(path + "input_layernorm", x)
            q, k, v = self.linear(path + "self_attn.qkv", h).split(
                [2048, 256, 256], dim=-1
            )
            q, k, v = [y.reshape(b, l, -1, 128).transpose(1, 2) for y in (q, k, v)]
            if name != "residual_lm":
                q, k = d.rope(q, c, s), d.rope(k, c, s)
            if name in self.kv:
                kc, vc = self.kv[name][i].unbind(0)
                if prefix is not None:
                    kc[:, :, prefix : prefix + l].copy_(k)
                    vc[:, :, prefix : prefix + l].copy_(v)
                    k, v = kc[:, :, : prefix + l], vc[:, :, : prefix + l]
                else:
                    kc.index_copy_(2, self.pos, k)
                    vc.index_copy_(2, self.pos, v)
                    k, v = kc, vc
            att = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, enable_gqa=True
            )
            x = x + self.linear(
                path + "self_attn.o_proj", att.transpose(1, 2).reshape(b, l, -1)
            )
            h = self.norm(path + "post_attention_layernorm", x)
            gate, up = self.linear(path + "mlp.gate_up", h).chunk(2, -1)
            x = x + self.linear(path + "mlp.down_proj", F.silu(gate) * up)
        return self.norm(name + ".norm", x)

    def prefill(self, voice, ids):
        ref = self.voices[voice + ".bk"].size(3)
        width = max(map(len, ids))
        n = ref + width
        assert len(ids) == self.batch and n < CACHE - 10
        for name, tag in [("base_lm", "b"), ("residual_lm", "r")]:
            for i, kv in enumerate("kv"):
                self.kv[name][:, i, :, :, :ref].copy_(
                    self.voices[voice + "." + tag + kv]
                )
        self.shift.copy_(torch.tensor([width - len(v) for v in ids], device=DEVICE))
        self.pos.fill_(n)
        self.cond.zero_()
        tokens = torch.tensor([[0] * (width - len(v)) + v for v in ids], device=DEVICE)
        positions = self.index[ref:n][None] - self.shift[:, None]
        # Left padding stays invisible in both the text prefill and subsequent acoustic steps.
        self.valid.copy_((self.index < ref) | (self.index >= ref + self.shift[:, None]))
        mask = self.valid[:, None, None, :n] & (
            self.index[:n] <= self.index[ref:n, None]
        )
        h = self.stack(
            "base_lm",
            self.w["base_lm.embed_tokens.weight"][tokens],
            positions,
            mask,
            ref,
        )
        r = self.linear("fusion_concat_proj", torch.cat([h, torch.zeros_like(h)], -1))
        self.lm.copy_(h[:, -1:])
        self.res.copy_(self.stack("residual_lm", r, positions, mask, ref)[:, -1:])
        return n

    def context(self):
        return torch.cat(
            [
                self.linear("lm_to_dit_proj", self.lm),
                self.linear("res_to_dit_proj", self.res),
            ],
            1,
        )

    def advance(self, x):
        stop = self.linear("stop_head", F.silu(self.linear("stop_proj", self.lm)))[
            :, 0
        ].argmax(-1)
        cls = (
            self.w["feat_encoder.special_token"]
            .view(1, 1, -1)
            .expand(self.batch, -1, -1)
        )
        feat = torch.cat([cls, self.linear("feat_encoder.in_proj", x)], 1)
        emb = self.linear(
            "enc_to_lm_proj",
            self.stack("feat_encoder.encoder", feat, self.index[None, :5])[:, :1],
        )
        pos = (self.pos - self.shift)[:, None]
        mask = (self.valid & (self.index <= self.pos))[:, None, None, :]
        h = self.stack("base_lm", emb, pos, mask)
        q = torch.round(torch.tanh(self.linear("fsq_layer.in_proj", h)) * 9) / 9
        self.lm.copy_(self.linear("fsq_layer.out_proj", q))
        r = self.linear("fusion_concat_proj", torch.cat([self.lm, emb], -1))
        self.res.copy_(self.stack("residual_lm", r, pos, mask))
        self.pos.add_(1)
        self.cond.copy_(x)
        return stop

    def step(self):
        mu = self.context()
        states = d.teacher_traj(self.flow, self.noise, mu, self.cond)
        targets = torch.stack([states[i] for i in d.student_points(6)], 1)
        prev = self.cond.clone()
        stop = self.advance(states[-1])
        return mu, prev, targets, stop

    def capture(self):
        self.noise.normal_()
        for _ in range(3):
            self.step()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.result = self.step()


def pending_batches(rows):
    shards = []
    for voice in sorted(set(r["voice"] for r in rows)):
        group = sorted(
            (r for r in rows if r["voice"] == voice), key=lambda r: len(r["ids"])
        )
        shards.extend(group[i : i + 48] for i in range(0, len(group), 48))
    random.Random(582).shuffle(shards)
    return [
        (i, s) for i, s in enumerate(shards) if not (OUT / f"b48-{i:04d}.npz").exists()
    ]


def collect(a):
    rows = json.loads(Path("tokens.json").read_text())
    OUT.mkdir(exist_ok=True)
    batches = pending_batches(rows)
    if not batches:
        return
    warm = batches[0][1][0]
    m = Teacher(a.batch)
    m.prefill(warm["voice"], [warm["ids"]] * a.batch)
    m.capture()
    print("captured", len(batches), "batches of", a.batch, flush=True)
    t0 = time.monotonic()
    total = 0
    good = 0
    for bi, (shard_id, batch) in enumerate(batches[: a.batches]):
        torch.manual_seed(600000 + shard_id)
        voice = batch[0]["voice"]
        ids = [r["ids"] for r in batch]
        n = m.prefill(voice, ids + [ids[-1]] * (a.batch - len(ids)))
        caps = np.array([min(CACHE - n, 6 * (len(v) - 1) + 10) for v in ids])
        done = np.zeros(len(ids), bool)
        buf = [
            torch.empty(
                (int(caps.max()), len(batch), *r.shape[1:]),
                dtype=torch.float16,
                device=DEVICE,
            )
            for r in m.result[:3]
        ]
        lengths = np.zeros(len(ids), np.int32)
        for t in range(int(caps.max())):
            m.noise.normal_()
            m.graph.replay()
            for b, r in zip(buf, m.result):
                b[t].copy_(r[: len(batch)])
            lengths[~done] += 1
            if t >= 3:
                done |= m.result[3][: len(batch)].cpu().numpy().astype(bool)
                if done.all() or ((t + 1 >= caps) | done).all():
                    break
        lengths = np.minimum(lengths, caps)
        keep = done & (lengths < caps)
        line, step = np.nonzero(
            (np.arange(t + 1)[None, :] < lengths[:, None]) & keep[:, None]
        )
        ix = torch.as_tensor(line, device=DEVICE)
        jx = torch.as_tensor(step, device=DEVICE)
        data = {
            k: b[jx, ix].cpu().numpy() for k, b in zip(("mu", "cond", "targets"), buf)
        }
        assert len(line) and all(np.isfinite(v).all() for v in data.values())
        data["line"] = np.array([r["line"] for r in batch], np.int32)[line]
        data["step"] = step.astype(np.int16)
        dst = OUT / f"b48-{shard_id:04d}.npz"
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez(f, **data, batch=a.batch, seed=600000 + shard_id)
        os.replace(dst.with_suffix(".partial"), dst)
        del buf, data
        total += len(line)
        good += int(keep.sum())
        print(
            f"{bi + 1}/{len(batches)} {voice} {len(batch)} lines, kept {keep.sum()}, {t + 1} iterations; cumulative {good} lines {total} patches {time.monotonic() - t0:.1f}s peak reserved {torch.cuda.max_memory_reserved() / 1e9:.2f}GB",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int)
    p.set_defaults(batch=48)
    torch.cuda.set_per_process_memory_fraction(
        9.0e9 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(3)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        collect(p.parse_args())
