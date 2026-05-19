"""Code predictor: given talker's last-layer hidden + group-0 tokens for ALL frames,
autoregressively predicts RVQ groups 1-15 in a batched manner.

Architecture (from talker.code_predictor.* weights):
  - small_to_mtp_projection: Linear(2048 → 1024) applied to all inputs
  - 5-layer Qwen3 LM (hidden=1024, q=16h×128d, kv=8h×128d, inter=3072)
  - Standard RoPE (rope_theta=1000000, no MRoPE)
  - 15 separate codec_embedding tables [2048, 2048] (groups 1-15)
  - 15 separate lm_head matrices [2048, 1024] (groups 1-15)

Batched API:
  groups = predictor.predict_all_frames(
      past_hiddens,   # [N, 2048] — talker last-layer hiddens for each frame
      group0_embeds,  # [N, 2048] — group-0 codec embeddings
      temperature, top_p,
  )  # → [[N group-1 tokens], [N group-2 tokens], ..., [N group-15 tokens]]

Performance:
  - All weights in bfloat16.
  - All layer weights stacked into [5, ...] tensors (eliminates dict lookups → no
    graph breaks in torch.compile → enables full-graph fusion).
  - The 5-layer decode compiled with torch.compile(mode="default", dynamic=True):
    Inductor fuses the ~40 separate CUDA ops per layer into ~8 Triton kernels,
    reducing kernel launch overhead by ~5×.
  - Pre-allocated KV cache: in-place slot writes instead of torch.cat.
  - All group tokens kept as CUDA tensors until final .tolist() (1 GPU-CPU sync).
"""

from __future__ import annotations
import math
import torch
import torch.nn.functional as F

# code_predictor constants
CP_HIDDEN     = 1024
CP_INTER      = 3072
CP_NUM_LAYERS = 5
CP_NUM_Q      = 16
CP_NUM_KV     = 8
CP_HEAD_DIM   = 128
CP_VOCAB      = 2048
CP_ROPE_THETA = 1000000.0
CP_Q_SIZE     = CP_NUM_Q * CP_HEAD_DIM   # 2048
CP_KV_SIZE    = CP_NUM_KV * CP_HEAD_DIM  # 1024
_MAX_CP_SEQ   = 20  # 2 prefill + 15 generation + 3 slack
_MAX_N        = 32
_GQA_REP      = CP_NUM_Q // CP_NUM_KV    # 2


class CodePredictor:
    """Batched code predictor: all frames processed together for each of 15 steps."""

    def __init__(self, weights: dict, device: str = "cuda"):
        self._w   = weights
        self._dev = device
        _d = torch.bfloat16

        self._proj_w = weights["small_to_mtp_projection.weight"].to(dtype=_d, device=device)
        self._proj_b = weights["small_to_mtp_projection.bias"].to(dtype=_d, device=device)
        self._norm_w = weights["model.norm.weight"].to(dtype=_d, device=device)

        # Stack all layer weights across the 5 layers → [5, ...] tensors.
        # This eliminates Python dict lookups inside the compiled decode function,
        # allowing torch.compile to trace the full 5-layer loop without graph breaks.
        def _stack(key):
            return torch.stack([
                weights[f"model.layers.{li}.{key}"].to(dtype=_d, device=device)
                for li in range(CP_NUM_LAYERS)
            ])

        self._s_ln1  = _stack("input_layernorm.weight")           # [5, 1024]
        self._s_q    = _stack("self_attn.q_proj.weight")          # [5, 2048, 1024]
        self._s_k    = _stack("self_attn.k_proj.weight")          # [5, 1024, 1024]
        self._s_v    = _stack("self_attn.v_proj.weight")          # [5, 1024, 1024]
        self._s_qn   = _stack("self_attn.q_norm.weight")          # [5, 128]
        self._s_kn   = _stack("self_attn.k_norm.weight")          # [5, 128]
        self._s_o    = _stack("self_attn.o_proj.weight")          # [5, 1024, 2048]
        self._s_ln2  = _stack("post_attention_layernorm.weight")  # [5, 1024]
        self._s_gate = _stack("mlp.gate_proj.weight")             # [5, 3072, 1024]
        self._s_up   = _stack("mlp.up_proj.weight")               # [5, 3072, 1024]
        self._s_down = _stack("mlp.down_proj.weight")             # [5, 1024, 3072]

        # codec_embedding[g] and lm_head[g] for groups 1-15
        self._codec_emb = [
            weights[f"model.codec_embedding.{g}.weight"].to(dtype=_d, device=device)
            for g in range(15)
        ]
        self._lm_head = [
            weights[f"lm_head.{g}.weight"].to(dtype=_d, device=device)
            for g in range(15)
        ]

        # RoPE tables in bfloat16
        inv_freq = 1.0 / (
            CP_ROPE_THETA
            ** (torch.arange(0, CP_HEAD_DIM, 2, dtype=torch.float32) / CP_HEAD_DIM)
        )
        positions = torch.arange(_MAX_CP_SEQ, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        _cos_f32 = torch.cos(freqs).repeat(1, 2)
        _sin_f32 = torch.sin(freqs).repeat(1, 2)
        self._cos = _cos_f32.to(dtype=_d, device=device)  # [MAX_SEQ, 128]
        self._sin = _sin_f32.to(dtype=_d, device=device)

        # Pre-extract per-step cos/sin slices to avoid per-call indexing overhead
        # Prefill uses positions 0, 1. Decode step g (1..14) uses position g+1 (2..15).
        self._cos_pf = self._cos[:2]                             # [2, 128]
        self._sin_pf = self._sin[:2]
        self._dec_cos = [self._cos[g + 1:g + 2] for g in range(1, 15)]  # 14 × [1, 128]
        self._dec_sin = [self._sin[g + 1:g + 2] for g in range(1, 15)]

        # Pre-allocated KV cache: [layers, max_N, KV_heads, max_seq, head_dim]
        buf_shape = (CP_NUM_LAYERS, _MAX_N, CP_NUM_KV, _MAX_CP_SEQ, CP_HEAD_DIM)
        self._kv_k = torch.empty(*buf_shape, dtype=_d, device=device)
        self._kv_v = torch.empty(*buf_shape, dtype=_d, device=device)

        # ── CUDA graph static buffers for N=1 fast-path ──────────────────────
        # Fixed T_MAX=16 (2 prefill + 14 decode) with causal masking; avoids
        # growing-slice dynamic shapes that prevent graph capture.
        _T = 16
        self._g1_kv_k = torch.zeros(CP_NUM_LAYERS, 1, CP_NUM_KV, _T, CP_HEAD_DIM, dtype=_d, device=device)
        self._g1_kv_v = torch.zeros(CP_NUM_LAYERS, 1, CP_NUM_KV, _T, CP_HEAD_DIM, dtype=_d, device=device)
        self._g1_ph   = torch.zeros(1, 2048, dtype=_d, device=device)
        self._g1_ge   = torch.zeros(1, 2048, dtype=_d, device=device)
        self._g1_out  = torch.zeros(15, dtype=torch.long, device=device)
        # Causal masks: at decode step g, query can attend to positions 0..g+2 (T_valid=g+3)
        self._g1_masks = [
            torch.cat([
                torch.zeros(1, 1, 1, g + 3, dtype=_d, device=device),
                torch.full((1, 1, 1, _T - (g + 3)), float('-inf'), dtype=_d, device=device),
            ], dim=-1)
            for g in range(14)
        ]
        self._g1_graph: "torch.cuda.CUDAGraph | None" = None

    def _run_n1_forward(self):
        """Single forward pass with static N=1 buffers. Called during warmup and graph capture."""
        _d = torch.bfloat16
        # ── Prefill ───────────────────────────────────────────────────────────
        h = torch.stack([self._g1_ph, self._g1_ge], dim=1) @ self._proj_w.T + self._proj_b  # [1,2,1024]
        for li in range(CP_NUM_LAYERS):
            normed = _rms_norm(h, self._s_ln1[li])
            q = (normed @ self._s_q[li].T).view(1, 2, CP_NUM_Q, CP_HEAD_DIM).transpose(1, 2)
            k = (normed @ self._s_k[li].T).view(1, 2, CP_NUM_KV, CP_HEAD_DIM).transpose(1, 2)
            v = (normed @ self._s_v[li].T).view(1, 2, CP_NUM_KV, CP_HEAD_DIM).transpose(1, 2)
            q = _rms_norm(q, self._s_qn[li])
            k = _rms_norm(k, self._s_kn[li])
            q = _apply_rope(q, self._cos_pf, self._sin_pf)
            k = _apply_rope(k, self._cos_pf, self._sin_pf)
            k_exp = k.repeat_interleave(_GQA_REP, dim=1)
            v_exp = v.repeat_interleave(_GQA_REP, dim=1)
            a = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
            h = h + a.transpose(1, 2).reshape(1, 2, CP_Q_SIZE) @ self._s_o[li].T
            normed2 = _rms_norm(h, self._s_ln2[li])
            gate = F.silu(normed2 @ self._s_gate[li].T)
            h = h + (gate * (normed2 @ self._s_up[li].T)) @ self._s_down[li].T
            self._g1_kv_k[li, 0, :, :2, :] = k.squeeze(0)
            self._g1_kv_v[li, 0, :, :2, :] = v.squeeze(0)

        # ── Group 1 from last prefill position ───────────────────────────────
        h_last = _rms_norm(h[:, 1, :], self._norm_w)   # [1, 1024]
        self._g1_out[0] = (h_last @ self._lm_head[0].T).argmax(-1)

        # ── 14 autoregressive decode steps (groups 2-15) ─────────────────────
        # Static shapes throughout: KV buffer always [5,1,8,16,128], masked per step.
        # Stale values beyond valid positions are hidden by per-step causal masks.
        for g in range(14):
            step_h = (
                self._codec_emb[g][self._g1_out[g:g+1]] @ self._proj_w.T + self._proj_b
            ).unsqueeze(1)                                         # [1, 1, 1024]
            cos_g  = self._dec_cos[g]                              # [1, 128]
            sin_g  = self._dec_sin[g]
            mask_g = self._g1_masks[g]                             # [1, 1, 1, 16]
            pos    = g + 2                                          # write slot in KV buffer
            for li in range(CP_NUM_LAYERS):
                normed = _rms_norm(step_h, self._s_ln1[li])
                q = (normed @ self._s_q[li].T).view(1, 1, CP_NUM_Q, CP_HEAD_DIM).transpose(1, 2)
                k = (normed @ self._s_k[li].T).view(1, 1, CP_NUM_KV, CP_HEAD_DIM).transpose(1, 2)
                v = (normed @ self._s_v[li].T).view(1, 1, CP_NUM_KV, CP_HEAD_DIM).transpose(1, 2)
                q = _rms_norm(q, self._s_qn[li])
                k = _rms_norm(k, self._s_kn[li])
                q = _apply_rope(q, cos_g, sin_g)
                k = _apply_rope(k, cos_g, sin_g)
                self._g1_kv_k[li, 0:1, :, pos:pos+1, :] = k
                self._g1_kv_v[li, 0:1, :, pos:pos+1, :] = v
                k_exp = self._g1_kv_k[li, 0:1].repeat_interleave(_GQA_REP, dim=1)
                v_exp = self._g1_kv_v[li, 0:1].repeat_interleave(_GQA_REP, dim=1)
                a = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask_g)
                step_h = step_h + a.transpose(1, 2).reshape(1, 1, CP_Q_SIZE) @ self._s_o[li].T
                normed2 = _rms_norm(step_h, self._s_ln2[li])
                gate = F.silu(normed2 @ self._s_gate[li].T)
                step_h = step_h + (gate * (normed2 @ self._s_up[li].T)) @ self._s_down[li].T
            h_cur = _rms_norm(step_h[:, 0, :], self._norm_w)      # [1, 1024]
            self._g1_out[g + 1] = (h_cur @ self._lm_head[g + 1].T).argmax(-1)

    def _ensure_n1_graph(self):
        if self._g1_graph is not None:
            return
        # Warmup (initialise CUDA kernel caches, JIT, etc.)
        for _ in range(3):
            self._run_n1_forward()
        torch.cuda.synchronize()
        # Capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_n1_forward()
        self._g1_graph = g
        print("[code_predictor] CUDA graph captured for N=1 fast-path")

    @torch.no_grad()
    def predict_all_frames(
        self,
        past_hiddens:  torch.Tensor,  # [N, 2048] float32 — talker last-layer outputs
        group0_embeds: torch.Tensor,  # [N, 2048] float32 — group-0 codec embeddings
        temperature: float = 0.8,
        top_p: float = 0.8,
    ) -> list[list[int]]:
        """Return list of 15 lists, each of length N: groups 1-15 for all N frames."""
        N = past_hiddens.shape[0]
        _d = torch.bfloat16

        # ── N=1 fast-path: CUDA graph replay (always greedy, ~0.5ms vs ~20ms) ─
        if N == 1:
            self._ensure_n1_graph()
            self._g1_ph.copy_(past_hiddens.squeeze(0).to(_d))
            self._g1_ge.copy_(group0_embeds.squeeze(0).to(_d))
            self._g1_graph.replay()
            toks = self._g1_out.tolist()          # single GPU→CPU sync
            return [[t] for t in toks]

        # ── N>1 batched path (unchanged) ──────────────────────────────────────
        dev = self._dev

        # Prefill: [N, 2, 2048] → [N, 2, 1024] → 5 layers
        prefill_in = torch.stack([past_hiddens, group0_embeds], dim=1).to(_d)
        h = prefill_in @ self._proj_w.T + self._proj_b   # [N, 2, 1024]

        for li in range(CP_NUM_LAYERS):
            normed = _rms_norm(h, self._s_ln1[li])
            q = (normed @ self._s_q[li].T).view(N, 2, CP_NUM_Q, CP_HEAD_DIM)
            k = (normed @ self._s_k[li].T).view(N, 2, CP_NUM_KV, CP_HEAD_DIM)
            v = (normed @ self._s_v[li].T).view(N, 2, CP_NUM_KV, CP_HEAD_DIM)
            q = _rms_norm(q, self._s_qn[li])
            k = _rms_norm(k, self._s_kn[li])
            q = _apply_rope(q.transpose(1, 2), self._cos_pf, self._sin_pf)
            k = _apply_rope(k.transpose(1, 2), self._cos_pf, self._sin_pf)
            v = v.transpose(1, 2)
            k_exp = k.repeat_interleave(_GQA_REP, dim=1)
            v_exp = v.repeat_interleave(_GQA_REP, dim=1)
            a = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
            out = a.transpose(1, 2).reshape(N, 2, CP_Q_SIZE)
            h = h + out @ self._s_o[li].T
            normed2 = _rms_norm(h, self._s_ln2[li])
            gate = F.silu(normed2 @ self._s_gate[li].T)
            up   = normed2 @ self._s_up[li].T
            h = h + (gate * up) @ self._s_down[li].T
            self._kv_k[li, :N, :, :2, :] = k
            self._kv_v[li, :N, :, :2, :] = v

        h_last = _rms_norm(h[:, -1:, :], self._norm_w)
        logits  = (h_last.squeeze(1) @ self._lm_head[0].T).float()
        all_toks: list[torch.Tensor] = [_sample_tok(logits, temperature, top_p)]

        for g in range(1, 15):
            prev_toks = all_toks[-1]
            step_h = (
                self._codec_emb[g - 1][prev_toks] @ self._proj_w.T + self._proj_b
            ).unsqueeze(1)
            T_total = g + 2
            kk = self._kv_k[:, :N, :, :T_total, :]
            kv = self._kv_v[:, :N, :, :T_total, :]
            step_h = _decode_all_layers(
                step_h, self._dec_cos[g - 1], self._dec_sin[g - 1],
                self._s_ln1, self._s_q, self._s_k, self._s_v,
                self._s_qn, self._s_kn, self._s_o, self._s_ln2,
                self._s_gate, self._s_up, self._s_down, kk, kv,
            )
            h_cur  = _rms_norm(step_h, self._norm_w)
            logits = (h_cur.squeeze(1) @ self._lm_head[g].T).float()
            all_toks.append(_sample_tok(logits, temperature, top_p))

        return [t.tolist() for t in all_toks]


def load_code_predictor_weights(model_name: str, verbose: bool = True) -> dict:
    import os
    from safetensors.torch import load_file
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    snap_base = os.path.join(
        hf_home, "hub",
        f"models--{model_name.replace('/', '--')}",
        "snapshots",
    )
    snap = os.path.join(snap_base, sorted(os.listdir(snap_base))[-1])
    path = os.path.join(snap, "model.safetensors")

    if verbose:
        print(f"[code_predictor] Loading {path} ...")
    raw = load_file(path, device="cuda")

    prefix = "talker.code_predictor."
    w = {}
    for k, v in raw.items():
        if k.startswith(prefix):
            w[k[len(prefix):]] = v.contiguous()
    del raw

    if verbose:
        print(f"[code_predictor] Extracted {len(w)} tensors")
    return w


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = x.float().pow(2).mean(-1, keepdim=True).add(eps).rsqrt().to(x.dtype)
    return x * rms * w


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [N, heads, T, head_dim], cos/sin [T, head_dim]."""
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :CP_HEAD_DIM // 2], x[..., CP_HEAD_DIM // 2:]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def _decode_all_layers(
    h:       torch.Tensor,  # [N, 1, CP_HIDDEN]
    cos_pos: torch.Tensor,  # [1, CP_HEAD_DIM]
    sin_pos: torch.Tensor,  # [1, CP_HEAD_DIM]
    # All layer weights stacked: first dim = layer index (constant, unrolled at compile)
    ln1_w:   torch.Tensor,  # [5, 1024]
    q_w:     torch.Tensor,  # [5, 2048, 1024]
    k_w:     torch.Tensor,  # [5, 1024, 1024]
    v_w:     torch.Tensor,  # [5, 1024, 1024]
    qn_w:    torch.Tensor,  # [5, 128]
    kn_w:    torch.Tensor,  # [5, 128]
    o_w:     torch.Tensor,  # [5, 1024, 2048]
    ln2_w:   torch.Tensor,  # [5, 1024]
    gate_w:  torch.Tensor,  # [5, 3072, 1024]
    up_w:    torch.Tensor,  # [5, 3072, 1024]
    down_w:  torch.Tensor,  # [5, 1024, 3072]
    kv_k:    torch.Tensor,  # [5, N, CP_NUM_KV, T_total, CP_HEAD_DIM]  dynamic T
    kv_v:    torch.Tensor,  # same
) -> torch.Tensor:
    """Run 5-layer decode step. Writes current K/V to kv_k/kv_v[:, :, :, -1, :] in-place."""
    N = h.shape[0]
    for li in range(CP_NUM_LAYERS):    # unrolled by torch.compile (constant bounds)
        normed = _rms_norm(h, ln1_w[li])
        q = (normed @ q_w[li].T).view(N, 1, CP_NUM_Q, CP_HEAD_DIM)
        k = (normed @ k_w[li].T).view(N, 1, CP_NUM_KV, CP_HEAD_DIM)
        v = (normed @ v_w[li].T).view(N, 1, CP_NUM_KV, CP_HEAD_DIM)
        q = _rms_norm(q, qn_w[li])
        k = _rms_norm(k, kn_w[li])
        q = _apply_rope(q.transpose(1, 2), cos_pos, sin_pos)
        k = _apply_rope(k.transpose(1, 2), cos_pos, sin_pos)
        v = v.transpose(1, 2)
        # In-place write to the reserved last slot in the buffer (no allocation)
        kv_k[li, :, :, -1:, :] = k
        kv_v[li, :, :, -1:, :] = v
        k_exp = kv_k[li].repeat_interleave(_GQA_REP, dim=1)   # [N, Q_heads, T, head_dim]
        v_exp = kv_v[li].repeat_interleave(_GQA_REP, dim=1)
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        out = attn.transpose(1, 2).reshape(N, 1, CP_Q_SIZE)
        h = h + out @ o_w[li].T
        normed2 = _rms_norm(h, ln2_w[li])
        gate = F.silu(normed2 @ gate_w[li].T)
        up   = normed2 @ up_w[li].T
        h = h + (gate * up) @ down_w[li].T
    return h


# Compile the hot decode path. dynamic=True handles varying T_total across steps.
# Inductor fuses ~40 ops per layer into ~8-10 Triton kernels → fewer kernel launches.
_decode_all_layers = torch.compile(
    _decode_all_layers,
    mode="default",
    dynamic=True,
    fullgraph=False,
)


def _sample_tok(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Sample from logits [N, vocab] (float32). Returns [N] CUDA LongTensor — no CPU sync."""
    if temperature == 0.0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_p, dim=-1)
        mask = (cum - sorted_p) > top_p
        sorted_p = sorted_p.masked_fill(mask, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        sampled = torch.multinomial(sorted_p, 1)
        return sorted_idx.gather(-1, sampled).squeeze(-1)
    return torch.multinomial(probs, 1).squeeze(-1)


def _batch_sample(logits: torch.Tensor, temperature: float, top_p: float) -> list[int]:
    """Legacy helper kept for external callers (forces CPU sync via .tolist())."""
    return _sample_tok(logits, temperature, top_p).tolist()
