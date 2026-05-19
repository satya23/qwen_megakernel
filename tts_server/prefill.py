"""Prefill for the Qwen3-TTS talker with dual-stream (text + codec) embeddings.

Architecture (confirmed from official modeling_qwen3_tts.py):
  The talker is a dual-stream model: each input position receives the SUM of
  a text embedding and a codec embedding.  In non-streaming inference mode
  (which is what we implement here), the full text is in the prefill and the
  codec stream carries the generation preamble tokens.

Prefill layout (for auto/NOTHINK language mode, no speaker):

  Pos 0 : text_proj(text_embed(<|im_start|>))   [text only, no codec]
  Pos 1 : text_proj(text_embed(assistant))       [text only, no codec]
  Pos 2 : text_proj(text_embed(\\n))             [text only, no codec]
  Pos 3 : tts_pad_embed + codec_embed(NOTHINK)   [codec preamble start]
  Pos 4 : tts_pad_embed + codec_embed(THINK_BOS)
  Pos 5 : tts_pad_embed + codec_embed(THINK_EOS)
  Pos 6  ..  6+M-1 : text_proj(text_embed(text_tok_i)) + codec_embed(PAD)
  Pos 6+M            : tts_eos_embed + codec_embed(PAD)
  Pos 6+M+1          : tts_pad_embed + codec_embed(BOS)  [NOT included: used as decode seed]

After build_tts_prompt + sequential_prefill, the decode loop starts with
step(CODEC_BOS_ID) which replicates the official model's last prefill position
(tts_pad + BOS_codec) and generates the first audio token.

RoPE: the talker uses standard sequential 1D RoPE for all positions.
      All 3 MRoPE sections share the same sequential position (0, 1, 2, ...).
      The base cos/sin tables are correct as-is; rebuild_audio_rope is a no-op.
"""

from __future__ import annotations
from typing import List, Optional

import torch
import torch.nn.functional as F


def build_tts_prompt(text: str, tokenizer, voice_description: str = "") -> List[int]:
    """Build the token IDs for a TTS inference request.

    Matches the official Qwen3TTSModel._build_assistant_text format:
      <|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n

    The first 3 tokens are the role header [im_start, assistant, \\n].
    Tokens [3:-5] are the text content.
    Tokens [-5:] are the trailing [im_end, \\n, im_start, assistant, \\n].
    """
    assistant_text = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer.encode(assistant_text, add_special_tokens=False)


def _text_proj(talker, hidden: torch.Tensor) -> torch.Tensor:
    """Apply talker text_projection: fc2(silu(fc1(x))). Input float32."""
    if talker._text_proj_fc1_w is None:
        return hidden
    fc1_w = talker._text_proj_fc1_w.float()
    fc1_b = talker._text_proj_fc1_b.float() if talker._text_proj_fc1_b is not None else None
    fc2_w = talker._text_proj_fc2_w.float()
    fc2_b = talker._text_proj_fc2_b.float() if talker._text_proj_fc2_b is not None else None
    mid = F.silu(hidden @ fc1_w.T + (fc1_b if fc1_b is not None else 0))
    return mid @ fc2_w.T + (fc2_b if fc2_b is not None else 0)


def _text_proj_tok(talker, tok_id: int) -> torch.Tensor:
    """Embed single text token and apply text_projection → float32 [HIDDEN_SIZE]."""
    raw = talker._text_embed_weight[tok_id].float()
    return _text_proj(talker, raw.unsqueeze(0)).squeeze(0)


def compute_tts_special_embeds(talker):
    """Return (tts_pad_embed, tts_bos_embed, tts_eos_embed) as float32 [HIDDEN_SIZE] tensors."""
    from tts_server.tts_model import TTS_PAD_TOKEN_ID, TTS_BOS_TOKEN_ID, TTS_EOS_TOKEN_ID
    pad = _text_proj_tok(talker, TTS_PAD_TOKEN_ID)
    bos = _text_proj_tok(talker, TTS_BOS_TOKEN_ID)
    eos = _text_proj_tok(talker, TTS_EOS_TOKEN_ID)
    return pad, bos, eos


def sequential_prefill(talker, prompt_ids: List[int]) -> None:
    """Prefill the talker KV cache with dual-stream (text + codec) embeddings.

    Matches the official Qwen3-TTS non-streaming prefill exactly:

      Pos 0-2 : text_proj(role_tok)                  [role: im_start, assistant, \\n]
      Pos 3   : tts_pad + codec(NOTHINK)              [codec preamble]
      Pos 4   : tts_pad + codec(THINK_BOS)
      Pos 5   : tts_pad + codec(THINK_EOS)
      Pos 6   : tts_bos + codec(PAD)                 [separator before text]
      Pos 7..7+M-1 : text_proj(text_tok_i) + codec(PAD)
      Pos 7+M : tts_eos + codec(PAD)
      Pos 8+M : tts_pad + codec(BOS)                 [BOS prefilled, seeds decode]

    After this call talker._position == 9+M and decode begins by sampling
    the first audio token from the prefill's final (BOS position) logits.
    trailing_text_hidden = tts_pad_embed (constant for all decode steps,
    non-streaming mode).
    """
    from tts_server.tts_model import (
        CODEC_NOTHINK_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID,
        CODEC_PAD_ID, CODEC_BOS_ID,
    )

    talker.reset()

    # Parse prompt_ids: [role(3), text_toks(M), trailing(5)]
    role_ids = prompt_ids[:3]
    text_ids = prompt_ids[3:-5]
    M = len(text_ids)

    # Compute special text-side embeddings [HIDDEN_SIZE] float32
    tts_pad_embed, tts_bos_embed, tts_eos_embed = compute_tts_special_embeds(talker)

    # Codec-side embeddings [HIDDEN_SIZE] float32 (from talker's codec embed table)
    codec_nothink   = talker._embed_weight[CODEC_NOTHINK_ID].float()
    codec_think_bos = talker._embed_weight[CODEC_THINK_BOS_ID].float()
    codec_think_eos = talker._embed_weight[CODEC_THINK_EOS_ID].float()
    codec_pad       = talker._embed_weight[CODEC_PAD_ID].float()
    codec_bos       = talker._embed_weight[CODEC_BOS_ID].float()

    seq_len = 3 + 4 + M + 1 + 1  # role(3) + preamble(4) + text(M) + tts_eos(1) + BOS(1) = M+9
    device  = "cuda"

    hidden = torch.zeros(seq_len, 2048, dtype=torch.float32, device=device)

    # Pos 0-2: role tokens (text only, no codec)
    for i, tok in enumerate(role_ids):
        hidden[i] = _text_proj_tok(talker, tok)

    # Pos 3-5: codec preamble (tts_pad + codec_X)
    hidden[3] = tts_pad_embed + codec_nothink
    hidden[4] = tts_pad_embed + codec_think_bos
    hidden[5] = tts_pad_embed + codec_think_eos

    # Pos 6: tts_bos + codec(PAD)  — separator signalling text → audio transition
    hidden[6] = tts_bos_embed + codec_pad

    # Pos 7..7+M-1: text tokens + codec PAD
    text_ids_t = torch.tensor(text_ids, dtype=torch.long, device=device)
    text_raw   = talker._text_embed_weight[text_ids_t].float()  # [M, HIDDEN]
    text_proj  = _text_proj(talker, text_raw)                   # [M, HIDDEN]
    hidden[7 : 7 + M] = text_proj + codec_pad.unsqueeze(0)

    # Pos 7+M: tts_eos + codec PAD
    hidden[7 + M] = tts_eos_embed + codec_pad

    # Pos 8+M: tts_pad + codec(BOS) — BOS is the last prefill position
    hidden[8 + M] = tts_pad_embed + codec_bos

    _run_talker_prefill_layers(talker, hidden, seq_len)


def batched_prefill(
    text_backbone,
    talker,
    prompt_ids: List[int],
) -> None:
    """Prefill using the Qwen3-1.7B text backbone for richer text representations.

    Falls back to sequential_prefill for the codec preamble construction; the
    text backbone only improves the text token embeddings, not the codec stream.
    TODO: integrate text backbone hidden states into dual-stream embeddings.
    """
    sequential_prefill(talker, prompt_ids)


def _run_talker_prefill_layers(
    talker,
    hidden: torch.Tensor,    # [seq_len, HIDDEN_SIZE] float32
    seq_len: int,
) -> None:
    """Run talker's 28 transformer layers over combined hidden states.

    Fills KV cache for positions 0..seq_len-1 and sets talker._position = seq_len.
    Uses standard sequential 1D RoPE (base tables unchanged).
    """
    from tts_server.tts_model import NUM_LAYERS, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, HIDDEN_SIZE
    import math

    causal_mask = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32, device="cuda"),
        diagonal=1,
    )
    positions = torch.arange(seq_len, device="cuda")
    cos = talker._cos_table[positions]
    sin = talker._sin_table[positions]

    layer_weights = talker._weights["layer_weights"]
    n_per_layer   = 11

    for layer_idx in range(NUM_LAYERS):
        base = layer_idx * n_per_layer
        w_input_norm = layer_weights[base + 0]
        w_q          = layer_weights[base + 1]
        w_k          = layer_weights[base + 2]
        w_v          = layer_weights[base + 3]
        w_q_norm     = layer_weights[base + 4]
        w_k_norm     = layer_weights[base + 5]
        w_o          = layer_weights[base + 6]
        w_post_norm  = layer_weights[base + 7]
        w_gate       = layer_weights[base + 8]
        w_up         = layer_weights[base + 9]
        w_down       = layer_weights[base + 10]

        normed = _rms_norm(hidden, w_input_norm.float())

        q = (normed @ w_q.float().T).reshape(seq_len, NUM_Q_HEADS,  HEAD_DIM)
        k = (normed @ w_k.float().T).reshape(seq_len, NUM_KV_HEADS, HEAD_DIM)
        v = (normed @ w_v.float().T).reshape(seq_len, NUM_KV_HEADS, HEAD_DIM)

        q = _rms_norm(q, w_q_norm.float())
        k = _rms_norm(k, w_k_norm.float())

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        talker._k_cache[layer_idx, :, :seq_len, :] = k.transpose(0, 1).to(torch.bfloat16)
        talker._v_cache[layer_idx, :, :seq_len, :] = v.transpose(0, 1).to(torch.bfloat16)

        repeats = NUM_Q_HEADS // NUM_KV_HEADS
        k_exp   = k.repeat_interleave(repeats, dim=1)
        v_exp   = v.repeat_interleave(repeats, dim=1)

        scale    = 1.0 / math.sqrt(HEAD_DIM)
        scores   = torch.einsum("shd,thd->sht", q, k_exp) * scale + causal_mask.unsqueeze(1)
        attn_w   = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("sht,thd->shd", attn_w, v_exp).reshape(seq_len, HIDDEN_SIZE)

        hidden = hidden + attn_out @ w_o.float().T

        normed2 = _rms_norm(hidden, w_post_norm.float())
        gate    = torch.nn.functional.silu(normed2 @ w_gate.float().T)
        up      = normed2 @ w_up.float().T
        hidden  = hidden + (gate * up) @ w_down.float().T

    talker._position = seq_len
    talker.rebuild_audio_rope(seq_len)  # no-op: base tables already correct

    # Store normed last hidden for CodePredictor initialization in decode loop.
    # The CP expects the same normalized hidden that _norm_out holds after a decode step.
    talker._prefill_last_norm_hidden = _rms_norm(
        hidden[-1].float(), talker._final_norm_weight.float()
    )


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return (x / rms) * w


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position encoding. x: [seq, heads, head_dim]."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin
