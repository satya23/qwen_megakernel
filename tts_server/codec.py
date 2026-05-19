"""Audio codec: Qwen3-TTS 12Hz speech tokenizer decoder → PCM.

Official decode flow (from modeling_qwen3_tts_tokenizer_v2.py):
  codes [B, 16, T]
  → SplitResidualVectorQuantizer.decode():
      rvq_first.decode(codes[:, :1, :])  → [B, 512, T]   (1 codebook, output_proj 256→512)
      rvq_rest.decode(codes[:, 1:, :])   → [B, 512, T]   (15 codebooks summed, output_proj 256→512)
      quantized = rvq_first + rvq_rest   → [B, 512, T]   ← SUM not concatenate
  → pre_conv: CausalConv1d(512→1024, k=3)       → [B, 1024, T]
  → pre_transformer.input_proj Linear(1024→512)  → [B, T, 512]
  → pre_transformer: 8 layers, hidden=512
  → pre_transformer.output_proj Linear(512→1024) → [B, T, 1024]
  → permute → [B, 1024, T]
  → upsample.0/1: CausalConvTranspose1d(1024,1024,k=2,s=2) + ConvNeXt  ×2
  → decoder.decoder.0: CausalConv1d(1024→1536, k=7)
  → decoder.decoder.1-4: SnakeBeta + CausalConvTranspose + 3×ResBlock
        .1: (1536→768,  k=16, s=8)
        .2: (768→384,   k=10, s=5)
        .3: (384→192,   k=8,  s=4)
        .4: (192→96,    k=6,  s=3)
  → decoder.decoder.5: SnakeBeta(96)
  → decoder.decoder.6: CausalConv1d(96→1, k=7)
  → clamp(-1,1) → float32 waveform → 24 kHz mono int16 PCM

Key weights:
  decoder.pre_conv.conv.weight         [1024, 512, 3]
  decoder.pre_transformer.input_proj.weight  [512, 1024]  + bias [512]
  decoder.pre_transformer.output_proj.weight [1024, 512]  + bias [1024]
  decoder.quantizer.rvq_first.output_proj.weight [512, 256, 1]   (no bias)
  decoder.quantizer.rvq_rest.output_proj.weight  [512, 256, 1]   (no bias)
"""

from __future__ import annotations
import math
import os
import struct
from typing import List

import torch
import torch.nn.functional as F

SAMPLE_RATE      = 24000
BYTES_PER_SAMPLE = 2
CHANNELS         = 1
# Upsampling: 2×2×8×5×4×3 = 1920 samples/token at 24 kHz → 12.5 Hz
SAMPLES_PER_TOKEN = 1920
AUDIO_TOKENS_PER_SEC = SAMPLE_RATE / SAMPLES_PER_TOKEN  # 12.5

# Peak normalization target.  None = disabled.
NORMALIZE_PEAK = 0.90

# CausalConvTranspose: stride = upsample_rate, kernel = 2 * upsample_rate
# Official: Qwen3TTSTokenizerV2CausalTransConvNet(in, out, 2*rate, rate)
# upsample_rates = [8, 5, 4, 3] → strides [8, 5, 4, 3], kernels [16, 10, 8, 6]
# right_pad = kernel_size - stride (trim right side after ConvTranspose1d)
_CT_STRIDE   = {2: 2, 6: 3, 8: 4, 10: 5, 16: 8}
_CT_RIGHT_PAD = {k: k - s for k, s in _CT_STRIDE.items()}


class Qwen3TTSCodec:
    """Wraps the Qwen3-TTS speech tokenizer decoder for per-token streaming."""

    def __init__(self, weights: dict, device: str = "cuda"):
        self._w   = weights
        self._dev = device
        self._n_pre_transformer_layers = 0
        self._setup()

    def _setup(self):
        w = self._w
        self._n_pre_transformer_layers = sum(
            1 for k in w
            if k.startswith("decoder.pre_transformer.layers.")
            and k.endswith(".input_layernorm.weight")
        )
        print(f"[codec] pre_transformer layers: {self._n_pre_transformer_layers}")

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device: str = "cuda",
    ) -> "Qwen3TTSCodec":
        from safetensors.torch import load_file

        hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        snap_base = os.path.join(
            hf_home, "hub",
            f"models--{model_name.replace('/', '--')}",
            "snapshots",
        )
        if os.path.isdir(snap_base):
            snap = os.path.join(snap_base, sorted(os.listdir(snap_base))[-1])
        else:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(model_name)

        st_path = os.path.join(snap, "speech_tokenizer", "model.safetensors")
        print(f"[codec] Loading {st_path}")
        weights = load_file(st_path, device="cpu")
        print(f"[codec] {len(weights)} tensors loaded")
        weights = {k: v.to(device) for k, v in weights.items()}
        return cls(weights, device)

    # ------------------------------------------------------------------
    def decode_token(self, token_id: int) -> bytes:
        return self._decode([token_id], None)

    def decode_batch(self, token_ids: List[int]) -> bytes:
        return self._decode(list(token_ids), None)

    # ------------------------------------------------------------------
    def decode_batch_with_groups(
        self, group0_ids: List[int], rest_ids_per_group: List[List[int]]
    ) -> bytes:
        """Decode with all 16 RVQ groups.

        group0_ids: T group-0 token IDs
        rest_ids_per_group: list of 15 lists, each of length T, for groups 1-15
        """
        return self._decode(group0_ids, rest_ids_per_group)

    @torch.no_grad()
    def _decode(
        self,
        token_ids: List[int],
        rest_ids_per_group: List[List[int]] | None = None,
    ) -> bytes:
        w   = self._w
        dev = self._dev
        ids = torch.tensor(token_ids, dtype=torch.long, device=dev)

        # ── 1. RVQ dequantize ──────────────────────────────────────────
        def _lookup(prefix: str, id_tensor: torch.Tensor) -> torch.Tensor:
            emb_sum = w[f"{prefix}._codebook.embedding_sum"].float()   # [2048, 256]
            clust   = w[f"{prefix}._codebook.cluster_usage"].float()
            return (emb_sum / clust.clamp(min=1e-5).unsqueeze(1))[id_tensor]  # [T, 256]

        # rvq_first: single codebook at layer 0
        code_first = _lookup("decoder.quantizer.rvq_first.vq.layers.0", ids)  # [T, 256]
        qpw_f = w["decoder.quantizer.rvq_first.output_proj.weight"].float()   # [512, 256, 1]
        x_first = F.conv1d(code_first.T.unsqueeze(0), qpw_f).squeeze(0).T    # [T, 512]

        # ── 2. rvq_rest (groups 1-15) — SUM their codebook outputs ────
        if rest_ids_per_group is not None and len(rest_ids_per_group) == 15:
            code_rest = torch.zeros(len(token_ids), 256, device=dev)
            for g in range(15):
                g_ids = torch.tensor(rest_ids_per_group[g], dtype=torch.long, device=dev)
                code_rest = code_rest + _lookup(f"decoder.quantizer.rvq_rest.vq.layers.{g}", g_ids)
            qpw_r = w["decoder.quantizer.rvq_rest.output_proj.weight"].float()   # [512, 256, 1]
            x_rest = F.conv1d(code_rest.T.unsqueeze(0), qpw_r).squeeze(0).T     # [T, 512]
            # Official: quantized = rvq_first + rvq_rest  (element-wise sum, NOT concat)
            x_quant = x_first + x_rest   # [T, 512]
        else:
            x_quant = x_first            # [T, 512]

        # ── 3. pre_conv: CausalConv1d(512→1024, k=3) ─────────────────
        # Causal padding: pad (k-1) on left, 0 on right
        pc_w = w["decoder.pre_conv.conv.weight"].float()   # [1024, 512, 3]
        pc_b = w["decoder.pre_conv.conv.bias"].float()     # [1024]
        x_c  = F.pad(x_quant.T.unsqueeze(0), (pc_w.shape[-1] - 1, 0))  # [1, 512, T+2]
        x_t  = F.conv1d(x_c, pc_w, pc_b).squeeze(0).T     # [T, 1024]

        # ── 4. input_proj: Linear(1024→512) ──────────────────────────
        ip_w = w["decoder.pre_transformer.input_proj.weight"].float()   # [512, 1024]
        ip_b = w["decoder.pre_transformer.input_proj.bias"].float()     # [512]
        x_t  = x_t @ ip_w.T + ip_b                                      # [T, 512]

        # ── 5. pre_transformer: full self-attention over all T frames ─
        for li in range(self._n_pre_transformer_layers):
            x_t = _pre_transformer_layer(x_t, li, w)   # [T, 512]

        # ── 6. norm + output_proj: Linear(512→1024) ───────────────────
        x_t = _rms_norm(x_t, w["decoder.pre_transformer.norm.weight"].float())
        op_w = w["decoder.pre_transformer.output_proj.weight"].float()   # [1024, 512]
        op_b = w["decoder.pre_transformer.output_proj.bias"].float()     # [1024]
        x_t  = x_t @ op_w.T + op_b                                       # [T, 1024]
        x    = x_t.T.unsqueeze(0)                                         # [1, 1024, T]

        # ── 7. Upsamplers: 2× CausalConvTranspose + ConvNeXt ─────────
        for i in range(2):
            p    = f"decoder.upsample.{i}"
            ct_w = w[f"{p}.0.conv.weight"].float()
            ct_b = w[f"{p}.0.conv.bias"].float()
            k    = ct_w.shape[-1]
            # CausalConvTranspose: no padding, then trim right_pad from output
            x = F.conv_transpose1d(x, ct_w, ct_b, stride=_CT_STRIDE[k])
            rp = _CT_RIGHT_PAD[k]
            if rp > 0:
                x = x[..., :-rp]
            x = _convnext_causal(x, f"{p}.1", w)

        # ── 8. decoder.decoder chain ───────────────────────────────────
        # .0: CausalConv1d(1024→1536, k=7)
        x = _causal_conv1d(x, w, "decoder.decoder.0.conv")

        # .1–.4: SnakeBeta + CausalConvTranspose + 3×ResBlock
        for pref in [
            "decoder.decoder.1",   # 1536→768,  k=16, s=8
            "decoder.decoder.2",   # 768→384,   k=10, s=5
            "decoder.decoder.3",   # 384→192,   k=8,  s=4
            "decoder.decoder.4",   # 192→96,    k=6,  s=4
        ]:
            x = _snake(x, w[f"{pref}.block.0.alpha"].float(),
                           w[f"{pref}.block.0.beta"].float())
            ct_w = w[f"{pref}.block.1.conv.weight"].float()
            ct_b = w[f"{pref}.block.1.conv.bias"].float()
            k = ct_w.shape[-1]
            x = F.conv_transpose1d(x, ct_w, ct_b, stride=_CT_STRIDE[k])
            rp = _CT_RIGHT_PAD[k]
            if rp > 0:
                x = x[..., :-rp]
            for rb, dil in enumerate([1, 3, 5]):
                x = _resblock(x, f"{pref}.block.{rb+2}", w, dilation=dil)

        # .5: SnakeBeta(96)
        x = _snake(x, w["decoder.decoder.5.alpha"].float(),
                       w["decoder.decoder.5.beta"].float())
        # .6: CausalConv1d(96→1, k=7)
        x = _causal_conv1d(x, w, "decoder.decoder.6.conv")

        # ── 9. PCM output ──────────────────────────────────────────────
        audio = x[0, 0]   # [T_audio]
        if NORMALIZE_PEAK is not None:
            peak = audio.abs().max().clamp(min=1e-6)
            audio = audio * (NORMALIZE_PEAK / peak)
        pcm = (audio.clamp(-1.0, 1.0) * 32767).to(torch.int16).cpu()
        return pcm.numpy().tobytes()

    # ------------------------------------------------------------------
    @staticmethod
    def silence(duration_ms: int = 100) -> bytes:
        return bytes(int(SAMPLE_RATE * duration_ms / 1000) * BYTES_PER_SAMPLE)

    @staticmethod
    def pcm_to_wav_header(n_samples: int) -> bytes:
        data_len = n_samples * BYTES_PER_SAMPLE
        return struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", data_len + 36, b"WAVE",
            b"fmt ", 16, 1, CHANNELS,
            SAMPLE_RATE, SAMPLE_RATE * BYTES_PER_SAMPLE,
            BYTES_PER_SAMPLE, 16,
            b"data", data_len,
        )


# ──────────────────────────────────────────────────────────────────────
# Module-level helpers (pure functions, no class state)
# ──────────────────────────────────────────────────────────────────────

def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over last dim. x: [..., d], w: [d]."""
    return x / x.pow(2).mean(-1, keepdim=True).add(eps).sqrt() * w


def _rope_cos_sin(T: int, head_dim: int, theta: float = 10000.0, device=None):
    """Standard RoPE: returns (cos, sin) each [T, head_dim]."""
    half = head_dim // 2
    pos  = torch.arange(T, dtype=torch.float32, device=device)
    freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    angles = torch.outer(pos, freq)         # [T, half]
    cos = torch.cat([torch.cos(angles)] * 2, dim=-1)  # [T, head_dim]
    sin = torch.cat([torch.sin(angles)] * 2, dim=-1)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [H, T, head_dim], cos/sin: [T, head_dim]."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.unsqueeze(0) + rotated * sin.unsqueeze(0)


def _sliding_causal_mask(T: int, window: int, device=None) -> torch.Tensor:
    """Causal + sliding window mask [T, T]: 0 where allowed, -1e9 elsewhere."""
    i = torch.arange(T, device=device).unsqueeze(1)
    j = torch.arange(T, device=device).unsqueeze(0)
    blocked = (j > i) | ((i - j) >= window)
    return blocked.float() * -1e9


def _snake(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """SnakeBeta: x + sin²(exp(α)·x) / (exp(β) + 1e-9).
    α and β are stored in log-space (exp applied at runtime, beta in denominator)."""
    a = alpha.exp().view(1, -1, 1)
    b = beta.exp().view(1, -1, 1)
    return x + torch.sin(a * x).pow(2) / (b + 1e-9)


def _causal_conv1d(x: torch.Tensor, w: dict, key: str) -> torch.Tensor:
    """CausalConv1d: pad (k-1) on left, 0 on right."""
    cw = w[f"{key}.weight"].float()
    cb = w[f"{key}.bias"].float()
    k  = cw.shape[-1]
    return F.conv1d(F.pad(x, (k - 1, 0)), cw, cb)


def _resblock(x: torch.Tensor, prefix: str, w: dict, dilation: int = 1) -> torch.Tensor:
    """ResBlock: act1 → causal_conv1(dilated k=7) → act2 → causal_conv2(k=1) → add residual."""
    h = _snake(x, w[f"{prefix}.act1.alpha"].float(),
                  w[f"{prefix}.act1.beta"].float())
    cw = w[f"{prefix}.conv1.conv.weight"].float()
    cb = w[f"{prefix}.conv1.conv.bias"].float()
    # Causal dilated conv: left_pad = (k-1)*dilation
    lp = (cw.shape[-1] - 1) * dilation
    h  = F.conv1d(F.pad(h, (lp, 0)), cw, cb, dilation=dilation)
    h  = _snake(h, w[f"{prefix}.act2.alpha"].float(),
                   w[f"{prefix}.act2.beta"].float())
    h  = _causal_conv1d(h, w, f"{prefix}.conv2.conv")
    return x + h


def _pre_transformer_layer(x: torch.Tensor, li: int, w: dict) -> torch.Tensor:
    """One layer of the pre_transformer: sliding-window causal self-attn (LayerScale) + SwiGLU MLP (LayerScale).

    Config: 16 heads × 64 head_dim, rope_theta=10000, sliding_window=72 (all layers).
    """
    p = f"decoder.pre_transformer.layers.{li}"
    T        = x.shape[0]
    num_heads = 16
    head_dim  = 64
    scale     = 1.0 / math.sqrt(head_dim)
    window    = 72

    # ── Self-attention ──────────────────────────────────────────────
    h = _rms_norm(x, w[f"{p}.input_layernorm.weight"].float())

    q_w = w[f"{p}.self_attn.q_proj.weight"].float()   # [1024, 512]
    k_w = w[f"{p}.self_attn.k_proj.weight"].float()
    v_w = w[f"{p}.self_attn.v_proj.weight"].float()
    o_w = w[f"{p}.self_attn.o_proj.weight"].float()   # [512, 1024]

    q = h @ q_w.T   # [T, 1024]
    k = h @ k_w.T
    v = h @ v_w.T

    q = q.view(T, num_heads, head_dim).transpose(0, 1)  # [H, T, 64]
    k = k.view(T, num_heads, head_dim).transpose(0, 1)
    v = v.view(T, num_heads, head_dim).transpose(0, 1)

    cos, sin = _rope_cos_sin(T, head_dim, theta=10000.0, device=x.device)
    q = _apply_rope(q, cos, sin)
    k = _apply_rope(k, cos, sin)

    mask = _sliding_causal_mask(T, window, device=x.device)  # [T, T]
    attn_logits = q @ k.transpose(-2, -1) * scale + mask.unsqueeze(0)  # [H, T, T]
    attn = torch.softmax(attn_logits, dim=-1)
    out  = (attn @ v).transpose(0, 1).contiguous().view(T, -1)   # [T, 1024]
    out  = out @ o_w.T                                            # [T, 512]

    ls = w[f"{p}.self_attn_layer_scale.scale"].float()
    x  = x + ls * out

    # ── SwiGLU MLP ─────────────────────────────────────────────────
    h2 = _rms_norm(x, w[f"{p}.post_attention_layernorm.weight"].float())

    gate = F.silu(h2 @ w[f"{p}.mlp.gate_proj.weight"].float().T)  # [T, 1024]
    up   = h2 @ w[f"{p}.mlp.up_proj.weight"].float().T             # [T, 1024]
    mlp  = (gate * up) @ w[f"{p}.mlp.down_proj.weight"].float().T  # [T, 512]

    ls2 = w[f"{p}.mlp_layer_scale.scale"].float()
    x   = x + ls2 * mlp

    return x


def _convnext_causal(x: torch.Tensor, prefix: str, w: dict) -> torch.Tensor:
    """ConvNeXt block with causal depthwise conv."""
    dw_w  = w[f"{prefix}.dwconv.conv.weight"].float()   # [C, 1, 7]
    dw_b  = w[f"{prefix}.dwconv.conv.bias"].float()
    nw    = w[f"{prefix}.norm.weight"].float()
    nb    = w[f"{prefix}.norm.bias"].float()
    pw1_w = w[f"{prefix}.pwconv1.weight"].float()
    pw1_b = w[f"{prefix}.pwconv1.bias"].float()
    pw2_w = w[f"{prefix}.pwconv2.weight"].float()
    pw2_b = w[f"{prefix}.pwconv2.bias"].float()
    gamma = w[f"{prefix}.gamma"].float()

    C = dw_w.shape[0]
    k = dw_w.shape[-1]
    residual = x
    # Causal depthwise conv
    h = F.conv1d(F.pad(x, (k - 1, 0)), dw_w, dw_b, groups=C)  # [1, C, T]
    h = h.squeeze(0).T                                            # [T, C]
    h = F.layer_norm(h, (C,), nw, nb)
    h = F.gelu(h @ pw1_w.T + pw1_b)
    h = (gamma * (h @ pw2_w.T + pw2_b)).T.unsqueeze(0)          # [1, C, T]
    return residual + h
