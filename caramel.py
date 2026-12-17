"""Honey TTS v1.1. Modified Caramel-2: Q8, six guided jumps, chunked decoding and voice continuation."""

import argparse
import json
import math
import re
import subprocess
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import ndimage, signal
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
OUT_DIR = ROOT / "generations"
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SAMPLE_RATE = 48000
OPENING = "You know what?"

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Caramel-2 Transformer Backbone
# ---------------------------------------------------------------------------

def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> Tuple[mx.array, mx.array]:
    dtype = q.dtype
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    return ((qf * cos) + (_rotate_half(qf) * sin)).astype(dtype), ((kf * cos) + (_rotate_half(kf) * sin)).astype(dtype)


class RotaryTable:
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: List[float], long_factor: List[float], cache_len: int):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = mx.array(np.cos(angles) * factor, dtype=mx.float32)
        self.sin = mx.array(np.sin(angles) * factor, dtype=mx.float32)

    def slice(self, length: int, offset: int = 0) -> Tuple[mx.array, mx.array]:
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos: mx.array) -> Tuple[mx.array, mx.array]:
        return self.cos[pos][None, None, None, :], self.sin[pos][None, None, None, :]


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def __call__(self, x: mx.array, rope: Optional[Tuple[mx.array, mx.array]], causal: bool,
                 past_kv: Optional[Tuple[mx.array, mx.array]] = None):
        B, L, _ = x.shape
        q, k, v = mx.split(self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if past_kv is not None:
            k = mx.concatenate([past_kv[0], k], axis=2)
            v = mx.concatenate([past_kv[1], v], axis=2)
        mask = "causal" if (causal and (L > 1 or past_kv is not None)) else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, self.q_dim)), (k, v)

    def step(self, x: mx.array, rope: Optional[Tuple[mx.array, mx.array]],
             kc: mx.array, vc: mx.array, pos: mx.array, mask: mx.array):
        B = x.shape[0]
        q, k, v = mx.split(self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(B, 1, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        idx = mx.arange(kc.shape[2], dtype=mx.int32)[None, None, :, None]
        w = idx == pos
        kc = mx.where(w, k, kc)
        vc = mx.where(w, v, vc)
        out = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, 1, self.q_dim)), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g, u = mx.split(self.gate_up_proj(x), [self.intermediate], axis=-1)
        return self.down_proj(nn.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)

    def __call__(self, x: mx.array, rope, causal: bool, past_kv: Optional[Tuple[mx.array, mx.array]] = None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(self, x: mx.array, rope, kc: mx.array, vc: mx.array, pos: mx.array, mask: mx.array):
        h, kc, vc = self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos, mask)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kc, vc


class TransformerStack(nn.Module):
    def __init__(self, hidden: int, intermediate: int, layers: int, heads: int, kv_heads: int,
                 head_dim: int, eps: float, vocab_size: int = 0, rope: Optional[RotaryTable] = None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self._rope = rope

    def __call__(self, x: mx.array, causal: bool = True,
                 past_kvs: Optional[Tuple[mx.array, mx.array]] = None, pos_offset: int = 0):
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x: mx.array, kcs: List[mx.array], vcs: List[mx.array], pos: mx.array, mask: mx.array):
        rope = self._rope.at(pos) if self._rope is not None else None
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
            nks.append(kc)
            nvs.append(vc)
        return self.norm(x), nks, nvs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.tanh(self.in_proj(x))
        return self.out_proj(mx.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = mx.zeros((1, 1, 1, h), dtype=mx.bfloat16)
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = mx.broadcast_to(self.special_token.astype(h.dtype), (B, T, 1, h.shape[-1]))
        out, _ = self.encoder(mx.concatenate([cls, h], axis=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def _sin_emb(self, val: float) -> mx.array:
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        return mx.array(np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=mx.bfloat16)

    def velocity(self, x: mx.array, both_mu: mx.array, t_emb: mx.array, both_cond: mx.array) -> mx.array:
        xp = self.in_proj(x)
        seq = mx.concatenate([both_mu, mx.broadcast_to(t_emb, (both_mu.shape[0], 1, self.hidden)), both_cond,
                              xp], axis=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1:, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"])
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: Path, student: Path) -> None:
        """Combine upstream weights and the trained decoder before quantization."""
        raw = mx.load(str(path))
        flow = mx.load(str(student))
        if flow.keys() != {k for k in raw if k.startswith("feat_decoder.estimator.")}:
            raise ValueError("Expected a complete Honey TTS decoder checkpoint.")
        raw.update(flow)
        renamed = {(k[len("feat_decoder."):] if k.startswith("feat_decoder.estimator.") else k): v.astype(mx.bfloat16)
                   for k, v in raw.items()}
        # Fuse projection weights for Apple Silicon inference
        fused = {}
        consumed = set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[:-len("q_proj.weight")]
                qk, kk, vk = pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"
                fused[pre + "qkv_proj.weight"] = mx.concatenate([renamed[qk], renamed[kk], renamed[vk]], axis=0)
                consumed.update((qk, kk, vk))
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[:-len("gate_proj.weight")]
                gk, uk = pre + "gate_proj.weight", pre + "up_proj.weight"
                fused[pre + "gate_up_proj.weight"] = mx.concatenate([renamed[gk], renamed[uk]], axis=0)
                consumed.update((gk, uk))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        self.load_weights(list(fused.items()), strict=True)
        mx.eval(self.parameters())


# ---------------------------------------------------------------------------
# Caramel-2 Audio Vocoder
# ---------------------------------------------------------------------------

def _snake(x: mx.array, a: mx.array) -> mx.array:
    s = mx.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(x: mx.array, w: mx.array, b: mx.array, pad: int, dil: int = 1, groups: int = 1) -> mx.array:
    if pad > 0:
        x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
    return mx.conv1d(x, w, stride=1, padding=0, dilation=dil, groups=groups) + b


class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int]):
        sd = {k: v.astype(mx.float32) for k, v in mx.load(str(path)).items()}
        self.rates = rates
        self.in0_w, self.in0_b, self.in0_g = sd["in0.w"], sd["in0.b"], int(sd["in0.w"].shape[0])
        self.in1_w, self.in1_b = sd["in1.w"], sd["in1.b"]
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                rus.append((sd[f"{rp}.a0"], sd[f"{rp}.w1"], sd[f"{rp}.b1"], int(sd[f"{rp}.w1"].shape[0]),
                            dil, 6 * dil, sd[f"{rp}.a2"], sd[f"{rp}.w3"], sd[f"{rp}.b3"]))
            self.blocks.append((sd[f"{bp}.sr_scale"], sd[f"{bp}.sr_bias"], sd[f"{bp}.up_a"],
                                sd[f"{bp}.up_w"], sd[f"{bp}.up_b"], stride, pad * 2 - (stride % 2), rus))
        self.out_a, self.out_w, self.out_b = sd["out.a"], sd["out.w"], sd["out.b"]
        mx.eval(*sd.values())

    def decode(self, latents: mx.array, state: Optional[dict] = None) -> np.ndarray:
        """Decode a full utterance or carry convolution history between live chunks."""
        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                # The next chunk needs exactly the inputs covered by left padding.
                if key in state:
                    x = mx.concatenate([state[key], x], axis=1)
                else:
                    x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
                state[key] = x[:, -pad:, :]
                pad = 0
            return _cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        x = causal("in", latents.astype(mx.float32), self.in0_w, self.in0_b, 6, self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a)
            x = mx.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if state is not None and trim:
                # A transposed convolution overlaps the next block by one stride.
                # Accumulate that tail before bias or the nonlinear residual layers.
                tail = x[:, -trim:, :]
                x = x[:, :-trim, :]
                if i in state:
                    x = mx.concatenate([x[:, :trim, :] + state[i], x[:, trim:, :]], axis=1)
                state[i] = tail
            elif trim:
                x = x[:, :-trim, :]
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
            if state is None:
                mx.eval(x)
        x = mx.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        mx.eval(x, state or {})
        return np.array(x[0, :, 0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Output Voice Conditioning & Loudness Mastering
# ---------------------------------------------------------------------------

def _trim_start(wav: np.ndarray) -> np.ndarray:
    # Keep 80 ms before the first 10 ms frame above -56 dBFS to protect soft consonants.
    frame = SAMPLE_RATE // 100
    rms = np.sqrt(np.mean(wav.reshape(-1, frame) ** 2, axis=1))
    first = int(np.argmax(rms > 10 ** (-56 / 20)))
    return wav[max(0, first - 8) * frame:]


def _save_audio(path: Path, wav: np.ndarray) -> None:
    # Keep the Opus conditioning, but only decode it again for explicit WAV output.
    encoded = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1",
         "-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k", "-frame_duration", "20",
         "-vbr", "on", "-f", "ogg", "-"],
        input=wav.astype("<f4", copy=False).tobytes(),
    )
    if path.suffix.lower() == ".wav":
        pcm, rate = sf.read(BytesIO(encoded), dtype="float32")
        sf.write(str(path), pcm, rate, subtype="PCM_24")
    else:
        path.write_bytes(encoded)


def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter (preserves natural dynamics)
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _six_step_schedule(est: FlowEstimator):
    """Six guided jumps on the original 16-point solver grid, skipping the initial zero update."""
    t = np.linspace(1.0, 0.0, 17, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    points = (0, 2, 5, 8, 10, 12, 15)
    jumps = []
    for a, b in zip(points, points[1:]):
        start, end = float(t[1 + a]), float(t[1 + b])
        dt = start - end
        w = 1.25 + 0.55 * (1.0 - math.cos(math.pi * a / 14)) / 2.0
        emb = est.time_mlp(est._sin_emb(start)) + est.delta_time_mlp(est._sin_emb(dt))
        jumps.append((mx.array(dt, dtype=mx.float32), emb.reshape(1, 1, -1), mx.array(w, dtype=mx.float32)))
    mx.eval(jumps)
    return jumps


def _ref_vec(ref_feat: np.ndarray) -> np.ndarray:
    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    return ref_vec / (np.linalg.norm(ref_vec) + 1e-8)


def _take_features(patches_np: np.ndarray, wav: np.ndarray, ref_vec: np.ndarray,
                   sr: int = SAMPLE_RATE) -> Optional[Dict[str, float]]:
    """Measure one take: harmonic clarity, vocal-fry share, pause murmur, speaker match. None if too short."""
    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)
    if len(wav) < win * 4:
        return None

    # 1. Single-voice harmonic clarity (HNR) & demonic/creaky vocal fry penalty
    band = signal.sosfilt(sos_voice, wav).astype(np.float32)
    n_f = (len(band) - win) // hop + 1
    strides = (band.strides[0] * hop, band.strides[0])
    frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
    frms = np.sqrt(np.mean(frames * frames, axis=1))
    p90 = float(np.percentile(frms, 90)) + 1e-8
    voiced = frames[frms > max(0.012, 0.25 * p90)]
    if len(voiced) >= 4:
        v = voiced - voiced.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(v, n=nfft, axis=1)
        ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
        e0 = ac[:, 0:1] + 1e-8
        r_win = ac[:, lag_lo:lag_hi] / e0
        peaks = r_win.max(axis=1)
        peak_lags = r_win.argmax(axis=1) + lag_lo
        hnr = float(np.median(peaks))
        fry_frac = float(np.mean(peak_lags > fry_lag))
    else:
        hnr, fry_frac = 0.0, 1.0

    # 2. Pause-gap crosstalk / background murmur penalty
    mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
    m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
    mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
    inner = mrms[15:-15] if len(mrms) > 40 else mrms
    mp90 = float(np.percentile(inner, 90)) + 1e-8
    quiet = inner[inner <= np.percentile(inner, 35)]
    bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
    bleed_pen = max(0.0, bleed - 0.03)

    # 3. Speaker timbre fidelity in latent patch space
    flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
    norms = np.linalg.norm(flat, axis=1)
    active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
    cand_vec = active.mean(axis=0)
    sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))
    return {"hnr": hnr, "fry": fry_frac, "bleed": bleed_pen, "sim": sim, "seconds": len(wav) / sr}


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0
    ref_vec = _ref_vec(ref_feat)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        f = _take_features(patches_np, wav, ref_vec, sr)
        if f is None:
            continue
        # 4. Batch duration consensus & clean stop
        dur_dev = abs(f["seconds"] - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * f["hnr"] - 2.2 * f["fry"] - 3.5 * f["bleed"] + 1.6 * f["sim"] - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx


def quant_spec(path: str, module: nn.Module, quant: Dict[str, int]):
    """Quantize transformer layers and the text embedding; keep small I/O projections in bf16.

    quant maps a part ("embed", "base_lm", "residual_lm", "feat_encoder", "estimator") to its bits.
    """
    if not hasattr(module, "to_quantized"):
        return False
    part = "embed" if path.endswith("embed_tokens") else path.split(".")[0]
    if part != "embed" and ".layers." not in path:
        return False
    bits = quant.get(part)
    return {"bits": bits, "group_size": 64} if bits else False


class CaramelEngine:
    def __init__(self, weights_dir: Path = WEIGHTS):
        # Keep macOS responsive on unified-memory Macs
        mx.set_memory_limit(6 * 1024**3)
        mx.set_cache_limit(256 * 1024**2)

        self.cfg = json.loads((weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])

        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        raw_voices = mx.load(str(weights_dir / "voices.safetensors"))
        self.openings = mx.load(str(ROOT / "openings.safetensors"))
        self.voices: Dict[str, Dict[str, object]] = {
            v: {
                "bk": raw_voices[f"{v}.bk"].astype(mx.bfloat16),
                "bv": raw_voices[f"{v}.bv"].astype(mx.bfloat16),
                "rk": raw_voices[f"{v}.rk"].astype(mx.bfloat16),
                "rv": raw_voices[f"{v}.rv"].astype(mx.bfloat16),
                "vec": np.array(raw_voices[f"{v}.vec"], dtype=np.float32),
            }
            for v in VOICES
            if f"{v}.bk" in raw_voices
        }
        self.model = CaramelAcousticModel(self.cfg)
        if self.cfg.get("distilled_steps") != 6 or not self.cfg.get("distilled_cfg"):
            raise ValueError("Expected Honey TTS v1 weights. See README.md for the download command.")
        quant = self.cfg["quantization"]
        nn.quantize(self.model, class_predicate=lambda p, m: quant_spec(p, m, quant))
        self.model.load_weights(str(weights_dir / "model.safetensors"), strict=True)
        mx.eval(self.model.parameters())
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"])

        self._flow_steps: Dict[int, object] = {}
        self._jumps = _six_step_schedule(self.model.estimator)
        self._ar_steps: Dict[Tuple[int, int], object] = {}

    def _get_flow_step(self, batch_size: int = 1):
        if batch_size not in self._flow_steps:
            est = self.model.estimator
            b = int(batch_size)

            def step(x, both_mu, t_emb, both_cond, w_s, dt_s):
                vel = est.velocity(mx.concatenate([x, x], axis=0), both_mu, t_emb, both_cond)
                pos_v, neg_v = vel[:b], vel[b:]
                pf, nf = pos_v.astype(mx.float32).reshape(b, -1), neg_v.astype(mx.float32).reshape(b, -1)
                st = (mx.sum(pf * nf, axis=1, keepdims=True) / (mx.sum(nf * nf, axis=1, keepdims=True) + 1e-8))
                base = neg_v * st.reshape(b, 1, 1).astype(pos_v.dtype)
                guided = base + (w_s * (pos_v - base).astype(mx.float32)).astype(pos_v.dtype)
                return x - dt_s.astype(x.dtype) * guided

            self._flow_steps[batch_size] = mx.compile(step)
        return self._flow_steps[batch_size]

    def _flow(self, x: mx.array, mu: mx.array, prefix_cond: mx.array) -> mx.array:
        cp = self.model.estimator.cond_proj(prefix_cond)
        both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
        both_cond = mx.concatenate([cp, cp], axis=0)
        step = self._get_flow_step(x.shape[0])
        for dt, emb, w in self._jumps:
            x = step(x, both_mu, emb, both_cond, w, dt)
        return x

    def _get_ar_step(self, cache_len: int, batch_size: int = 1):
        key = (cache_len, batch_size)
        if key not in self._ar_steps:
            m = self.model
            nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)

            def step(lm_h, pred_feat, pos, *caches):
                bk, bv = list(caches[:nb]), list(caches[nb:2 * nb])
                rk, rv = list(caches[2 * nb:2 * nb + nr]), list(caches[2 * nb + nr:])
                stop = mx.argmax(m.stop_head(nn.silu(m.stop_proj(lm_h))), axis=-1)
                emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
                idx = mx.arange(cache_len, dtype=mx.int32)
                mask = mx.where(idx <= pos, mx.array(0.0, dtype=mx.bfloat16),
                                mx.array(-1e9, dtype=mx.bfloat16))[None, None, None, :]
                nlm, nbk, nbv = m.base_lm.step(emb, bk, bv, pos, mask)
                nlm_q = m.fsq_layer(nlm)
                rin = m.fusion_concat_proj(mx.concatenate([nlm_q, emb], axis=-1))
                nres, nrk, nrv = m.residual_lm.step(rin, rk, rv, pos, mask)
                return (stop, nlm_q[:, 0, :], nres[:, 0, :], *nbk, *nbv, *nrk, *nrv)

            self._ar_steps[key] = mx.compile(step)
        return self._ar_steps[key]

    def _prepare_prefix(self, text: str, voice: str, style: str):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if not text.strip():
            raise ValueError("Input text cannot be empty.")
        tone = f"({STYLES[style]})" if STYLES[style] else ""
        opening = self.openings[voice]
        text_ids = self.tokenizer.encode(f"{tone}{OPENING} {text}") + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])
        prefix_len = ref_prefix_len + len(text_ids)
        target_start = prefix_len + len(opening)
        if target_start >= self.max_length:
            raise ValueError("Text too long for the model context.")
        # Keep the target noise shape independent of the hidden opening.
        cap = min(4096, 6 * len(self.tokenizer.encode(tone + text)) + 10, self.max_length - target_start)
        cache_len = 512
        while cache_len < target_start + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)

        m = self.model
        tok_mx = mx.array(np.array(text_ids, dtype=np.int32)[None, :], dtype=mx.int32)
        text_emb = m.base_lm.embed_tokens(tok_mx)
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len)
        lm_h = enc_out[:, -1, :]

        res_in = m.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
        _, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len)

        pad = cache_len - prefix_len
        caches = (
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
        )
        # Replay the stored speech once, before branching into any additional takes.
        step = self._get_ar_step(cache_len, 1)
        for i, patch in enumerate(opening):
            pos = mx.array(prefix_len + i, dtype=mx.int32)
            _, lm_h, res_h, *caches = step(lm_h, patch[None], pos, *caches)
        return lm_h, res_h, opening[-1:], caches, target_start, cap, cache_len

    def _patches(self, text: str, voice: str, seed: int, style: str) -> Iterator[mx.array]:
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(text, voice, style)
        m = self.model
        mx.random.seed(int(seed))
        ar_step = self._get_ar_step(cache_len, 1)
        noise = mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
        mx.eval(lm_h, res_h, prefix_cond, noise, *caches)

        for i in range(cap):
            mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
            pred = self._flow(noise[i], mu, prefix_cond)

            out = ar_step(lm_h, pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, pred, lm_h, res_h, *caches)
            yield pred
            if i > 2 and int(stop[0].item()) == 1:
                break

    def _patches_batch(self, text: str, voice: str, seed: int, style: str, batch_size: int) -> list:
        """Generate `batch_size` seeds in parallel using one shared prefix prefill.

        Candidate k uses seed + k. Returns (patches, stopped) per candidate; stopped is False for a cut-off take.
        """
        b = max(1, min(4, int(batch_size)))
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style
        )
        m = self.model
        lm_h = mx.repeat(lm_h, b, axis=0)
        res_h = mx.repeat(res_h, b, axis=0)
        prefix_cond = mx.repeat(prefix_cond, b, axis=0)
        caches = tuple(mx.repeat(c, b, axis=0) for c in caches)

        noises = []
        for k in range(b):
            mx.random.seed(int(seed) + k)
            noises.append(mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16))
        noise = mx.concatenate(noises, axis=1)

        ar_step = self._get_ar_step(cache_len, b)
        mx.eval(lm_h, res_h, prefix_cond, noise, *caches)

        seqs = [[] for _ in range(b)]
        done = [False] * b
        finish_lens = []
        runaway_cap = cap

        for i in range(cap):
            mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(b, 2, -1)
            pred = self._flow(noise[i], mu, prefix_cond)

            out = ar_step(lm_h, pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, pred, lm_h, res_h, *caches)

            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    seqs[k].append(pred[k:k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)

            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break

        return [(mx.concatenate(seqs[k], axis=1), done[k]) for k in range(b)]

    def stream(self, text: str, voice: str = VOICES[0]) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        state = {}
        self.vocoder.decode(self.openings[voice].reshape(1, -1, self.feat_dim), state)
        pending = []
        for patch in self._patches(text, voice, 697, "normal"):
            pending.append(patch)
            if len(pending) == 2:  # 320 ms of audio
                yield self.vocoder.decode(mx.concatenate(pending, axis=1), state)
                pending.clear()
        if pending:
            yield self.vocoder.decode(pending[0], state)

    def _decode(self, patches_mx: mx.array, stopped: bool, voice: str) -> tuple:
        # Decode with the opening's acoustic history, but never play or score the opening.
        opening = self.openings[voice].reshape(1, -1, self.feat_dim)
        latents = mx.concatenate([opening, patches_mx], axis=1)
        state = {}
        wav = np.concatenate([self.vocoder.decode(latents[:, i:i + 8], state)
                              for i in range(0, latents.shape[1], 8)])
        skip = opening.shape[1] * math.prod(self.vocoder.rates)
        return np.array(patches_mx.astype(mx.float32), dtype=np.float32), wav[skip:], stopped

    def generate(self, text: str, voice: str = "caramel-2-female", seed: int = 697,
                 style: str = "normal", output: Optional[Path] = None,
                 best_of: int = 1) -> Tuple[Path, float, float]:
        t0 = time.perf_counter()
        decoded = [self._decode(*take, voice) for take in self._patches_batch(text, voice, seed, style, best_of)]
        best_idx = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = _master_audio(decoded[best_idx][1], SAMPLE_RATE)
        if not PAUSE_RE.match(text.lstrip()):
            wav = _trim_start(wav)
        mx.clear_cache()

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = OUT_DIR / f"{name}.opus", 2
            while out_path.exists():
                out_path, take = OUT_DIR / f"{name}_{take}.opus", take + 1
        else:
            if output.suffix.lower() not in (".opus", ".wav"):
                output = output.with_name(output.name + ".opus")
            out_path = output if output.is_absolute() else OUT_DIR / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _save_audio(out_path, wav)

        elapsed = time.perf_counter() - t0
        duration = len(wav) / SAMPLE_RATE
        return out_path, duration, elapsed


def main():
    parser = argparse.ArgumentParser(description="Honey TTS v1.1 speech synthesis on Apple Silicon (MLX).")
    parser.add_argument("text", help="Text to speak (supports natural punctuation, um/uh, and <p:200>/<p:500>/<p:900>).")
    parser.add_argument("-v", "--voice", choices=VOICES, default="caramel-2-female", help="Voice (default: caramel-2-female).")
    parser.add_argument("--tone", choices=tuple(STYLES), default="normal", help="Delivery tone (default: normal).")
    parser.add_argument("-o", "--output", type=Path, help="Output .opus (default) or .wav inside generations/ (or a full path).")
    parser.add_argument("--seed", type=int, default=697, help="Random seed (default: 697).")
    parser.add_argument("--best-of", type=int, default=1, choices=(1, 2, 3, 4),
                        help="Parallel candidates to generate and auto-select from (default: 1).")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="Honey TTS weights folder (default: weights).")
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("there is no text to speak")
    if not (args.weights / "model.safetensors").exists():
        parser.error(f"the model isn't in {args.weights}. README.md has the download command.")

    engine = CaramelEngine(args.weights)
    path, duration, elapsed = engine.generate(args.text, voice=args.voice, seed=args.seed, style=args.tone,
                                              output=args.output, best_of=args.best_of)
    print(f"Saved {path} ({duration:.2f}s audio in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
