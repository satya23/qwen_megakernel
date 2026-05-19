"""Weight loading and Decoder wrapper for the Qwen3-TTS talker.

The talker decoder is a small Qwen3-style LM (20 layers, hidden=1024,
intermediate=2048, 16 Q-heads, 2 KV-heads, head_dim=128) that generates
audio codebook tokens conditioned on a Qwen3-1.7B text backbone.

This module:
  1. Loads the full Qwen3-TTS model via HuggingFace
  2. Extracts ONLY the talker LM weights (not the text backbone)
  3. Packs them into the format expected by the megakernel
  4. Exposes a MegakernelTalker that wraps the existing Decoder API
"""

import math
import struct
import os
import torch

# ---------------------------------------------------------------------------
# Talker architecture constants — must match the -D flags in build_tts.py.
# Confirmed from weight shapes in model.safetensors:
#   q_proj [2048,2048] → NUM_Q_HEADS=16, k_proj [1024,2048] → NUM_KV_HEADS=8
#   gate_proj [6144,2048] → INTERMEDIATE_SIZE=6144
#   codec_head [3072,2048] → VOCAB_SIZE=3072
# ---------------------------------------------------------------------------
NUM_LAYERS        = 28
NUM_Q_HEADS       = 16
NUM_KV_HEADS      = 8
HEAD_DIM          = 128
HIDDEN_SIZE       = 2048
INTERMEDIATE_SIZE = 6144
Q_SIZE            = NUM_Q_HEADS * HEAD_DIM   # 2048
KV_SIZE           = NUM_KV_HEADS * HEAD_DIM  # 1024
MAX_SEQ_LEN       = 2048  # 13 tok/s * ~157 sec max audio
ROPE_THETA        = 1000000.0

# Confirmed from Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice config.json
CODEC_BOS_ID      = 2149
CODEC_EOS_ID      = 2150   # stop generation when this token is produced
CODEC_PAD_ID       = 2148
CODEC_NOTHINK_ID   = 2155
CODEC_THINK_ID     = 2154
CODEC_THINK_BOS_ID = 2156  # confirms from talker_config.codec_think_bos_id
CODEC_THINK_EOS_ID = 2157  # confirms from talker_config.codec_think_eos_id

# Audio token rate and codebook groups
AUDIO_TOKENS_PER_SEC = 13   # position_id_per_seconds from config
NUM_CODE_GROUPS      = 16   # talker predicts group-0; code predictor handles 1-15
CODEC_FRAME_TOKENS   = 1    # one talker token = one 13 Hz frame

# Language tokens in the codec vocabulary (from talker_config.codec_language_id)
CODEC_LANGUAGE_ENGLISH  = 2050
CODEC_LANGUAGE_CHINESE  = 2055
CODEC_LANGUAGE_JAPANESE = 2058
CODEC_LANGUAGE_KOREAN   = 2064
CODEC_LANGUAGE_FRENCH   = 2061
CODEC_LANGUAGE_GERMAN   = 2053
CODEC_LANGUAGE_SPANISH  = 2054

# Text-side special tokens (in Qwen3-1.7B text vocab, not talker vocab)
TTS_PAD_TOKEN_ID = 151671  # <|tts_pad|>  — added to codec embed at each decode step
TTS_BOS_TOKEN_ID = 151672  # <|tts_bos|>
TTS_EOS_TOKEN_ID = 151673  # <|tts_eos|>
IM_START_TOKEN   = 151644
IM_END_TOKEN     = 151645

MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


# ---------------------------------------------------------------------------
# Weight key mapping: talker weights live under "talker." prefix in the
# full model state dict.  Verify the exact prefix by inspecting:
#   list(model.state_dict().keys())[:20]
# on the actual machine after loading the model.
# ---------------------------------------------------------------------------
TALKER_PREFIX = "talker."     # confirmed: talker.model.layers.X.* from safetensors index


def _talker_key(suffix: str) -> str:
    return f"{TALKER_PREFIX}model.{suffix}"


def _find_local_snapshot(model_name: str) -> str | None:
    """Return the local HF cache snapshot directory for model_name, or None."""
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    snap_base = os.path.join(
        hf_home, "hub",
        f"models--{model_name.replace('/', '--')}",
        "snapshots",
    )
    if os.path.isdir(snap_base):
        snaps = sorted(os.listdir(snap_base))
        if snaps:
            return os.path.join(snap_base, snaps[-1])
    return None


def load_talker_weights(model_name: str = MODEL_NAME, verbose: bool = True):
    """Load Qwen3-TTS talker weights directly via safetensors.

    Bypasses AutoModelForCausalLM — transformers does not need to recognise
    'qwen3_tts'. Prefers local HF cache; falls back to hf_hub_download if not
    found locally (requires network).
    """
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN")

    if verbose:
        print(f"Locating safetensors for {model_name} ...")

    snap = _find_local_snapshot(model_name)
    if snap:
        sf_paths = sorted(
            os.path.join(snap, f)
            for f in os.listdir(snap)
            if f.endswith(".safetensors") and "speech_tokenizer" not in f
        )
        if verbose:
            print(f"  Found local snapshot: {snap}")
    else:
        from huggingface_hub import hf_hub_download, list_repo_files
        all_files = list(list_repo_files(model_name, token=hf_token))
        sf_names = sorted(f for f in all_files if f.endswith(".safetensors") and "speech_tokenizer" not in f)
        if not sf_names:
            raise FileNotFoundError(f"No .safetensors files in {model_name}")
        sf_paths = []
        for sf in sf_names:
            if verbose:
                print(f"  Downloading {sf} ...")
            sf_paths.append(hf_hub_download(model_name, filename=sf, token=hf_token))

    state = {}
    for path in sf_paths:
        if verbose:
            print(f"  Loading {os.path.basename(path)} ...")
        state.update(load_file(path, device="cuda"))

    if verbose:
        print(f"  Loaded {len(state)} tensors. Extracting talker weights ...")

    # Load tokenizer — prefer local cache, avoid network calls
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, token=hf_token, trust_remote_code=True,
            local_files_only=(snap is not None),
        )
    except Exception:
        if verbose:
            print("  Tokenizer fallback: using Qwen/Qwen3-0.6B ...")
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B", token=hf_token,
            local_files_only=(_find_local_snapshot("Qwen/Qwen3-0.6B") is not None),
        )

    # Build RoPE tables for the talker (standard text RoPE; audio MRoPE is applied
    # per-request in rebuild_audio_rope() after sequential_prefill)
    inv_freq = 1.0 / (
        ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    )
    positions = torch.arange(MAX_SEQ_LEN, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos_table = torch.cos(freqs).repeat(1, 2).to(torch.bfloat16).cuda().contiguous()
    sin_table = torch.sin(freqs).repeat(1, 2).to(torch.bfloat16).cuda().contiguous()

    # Collect per-layer weights (11 tensors per layer, same layout as 0.6B)
    layer_weights = []
    for i in range(NUM_LAYERS):
        p = _talker_key(f"layers.{i}.")
        layer_weights.extend([
            state[p + "input_layernorm.weight"].contiguous(),
            state[p + "self_attn.q_proj.weight"].contiguous(),
            state[p + "self_attn.k_proj.weight"].contiguous(),
            state[p + "self_attn.v_proj.weight"].contiguous(),
            state[p + "self_attn.q_norm.weight"].contiguous(),
            state[p + "self_attn.k_norm.weight"].contiguous(),
            state[p + "self_attn.o_proj.weight"].contiguous(),
            state[p + "post_attention_layernorm.weight"].contiguous(),
            state[p + "mlp.gate_proj.weight"].contiguous(),
            state[p + "mlp.up_proj.weight"].contiguous(),
            state[p + "mlp.down_proj.weight"].contiguous(),
        ])

    codec_embed_key = _talker_key("codec_embedding.weight")   # [3072, 2048] — audio tokens
    text_embed_key  = _talker_key("text_embedding.weight")    # [151936, 2048] — text prefix
    norm_key        = _talker_key("norm.weight")
    lm_key          = f"{TALKER_PREFIX}codec_head.weight"     # [3072, 2048]

    codec_embed_weight = state[codec_embed_key].contiguous()
    text_embed_weight  = state[text_embed_key].contiguous()
    lm_head_weight     = state.get(lm_key, codec_embed_weight).contiguous()

    # text_projection: 2-layer MLP fc2(silu(fc1(x))) maps thinker-embed → talker space
    # Applied to raw text embeddings in sequential_prefill (matches full model's usage:
    # text_projection is applied to thinker layer-0 outputs, not final hidden states).
    tp_prefix = f"{TALKER_PREFIX}text_projection."
    text_proj_fc1_w = state.get(f"{tp_prefix}linear_fc1.weight")
    text_proj_fc1_b = state.get(f"{tp_prefix}linear_fc1.bias")
    text_proj_fc2_w = state.get(f"{tp_prefix}linear_fc2.weight")
    text_proj_fc2_b = state.get(f"{tp_prefix}linear_fc2.bias")

    if text_proj_fc1_w is not None:
        if verbose:
            print(f"  text_projection: fc1{list(text_proj_fc1_w.shape)}, "
                  f"fc2{list(text_proj_fc2_w.shape)}")
        text_proj_fc1_w = text_proj_fc1_w.contiguous()
        text_proj_fc1_b = text_proj_fc1_b.contiguous() if text_proj_fc1_b is not None else None
        text_proj_fc2_w = text_proj_fc2_w.contiguous()
        text_proj_fc2_b = text_proj_fc2_b.contiguous() if text_proj_fc2_b is not None else None
    else:
        if verbose:
            print("  text_projection: NOT FOUND in weights (will skip in prefill)")

    weights = dict(
        embed_weight=codec_embed_weight,      # used by megakernel decode (audio tokens)
        text_embed_weight=text_embed_weight,  # used by sequential_prefill (text tokens)
        layer_weights=layer_weights,
        final_norm_weight=state[norm_key].contiguous(),
        lm_head_weight=lm_head_weight,
        cos_table=cos_table,
        sin_table=sin_table,
        inv_freq=inv_freq,  # stored for audio MRoPE table building
        text_proj_fc1_w=text_proj_fc1_w,
        text_proj_fc1_b=text_proj_fc1_b,
        text_proj_fc2_w=text_proj_fc2_w,
        text_proj_fc2_b=text_proj_fc2_b,
    )

    del state
    torch.cuda.empty_cache()
    return weights, tokenizer


def _pack_layer_weights(layer_weights: list) -> torch.Tensor:
    """Pack flat 11-tensor-per-layer list into LDGLayerWeights pointer blob."""
    ptr_size  = 8
    n_ptrs    = 11
    struct_bytes = n_ptrs * ptr_size
    buf = bytearray(NUM_LAYERS * struct_bytes)
    for i in range(NUM_LAYERS):
        for j in range(n_ptrs):
            ptr = layer_weights[i * n_ptrs + j].data_ptr()
            struct.pack_into("Q", buf, (i * n_ptrs + j) * ptr_size, ptr)
    t = torch.frombuffer(buf, dtype=torch.uint8).cuda()
    return t


class MegakernelTalker:
    """Stateful talker decoder backed by the megakernel.

    Drop-in replacement for qwen_megakernel.model.Decoder, but targeting
    the TTS talker architecture (20 layers, hidden=1024, inter=2048, 2 KV heads).
    """

    def __init__(
        self,
        weights=None,
        tokenizer=None,
        model_name: str = MODEL_NAME,
        verbose: bool = True,
    ):
        # Build (or retrieve cached) TTS extension before anything else
        from tts_server.build_tts import get_tts_extension
        get_tts_extension()

        self._decode_op = torch.ops.qwen_megakernel_tts_C.decode

        if weights is None:
            weights, tokenizer = load_talker_weights(model_name, verbose=verbose)

        self.tokenizer = tokenizer
        self._position = 0
        self._weights  = weights  # keep alive

        self._embed_weight       = weights["embed_weight"]        # codec embedding [3072, 2048]
        self._text_embed_weight  = weights["text_embed_weight"]  # text embedding [151936, 2048]
        self._final_norm_weight  = weights["final_norm_weight"]
        self._lm_head_weight     = weights["lm_head_weight"]
        self._inv_freq           = weights["inv_freq"]  # [64] — for audio MRoPE building
        # text_projection: fc2(silu(fc1(x))), maps thinker embed → talker space
        self._text_proj_fc1_w    = weights.get("text_proj_fc1_w")  # [2048, 2048] or None
        self._text_proj_fc1_b    = weights.get("text_proj_fc1_b")  # [2048] or None
        self._text_proj_fc2_w    = weights.get("text_proj_fc2_w")
        self._text_proj_fc2_b    = weights.get("text_proj_fc2_b")
        # Base tables (text RoPE, immutable); _cos_table/_sin_table are rebuilt per request
        self._base_cos_table     = weights["cos_table"]
        self._base_sin_table     = weights["sin_table"]
        self._cos_table          = self._base_cos_table.clone()
        self._sin_table          = self._base_sin_table.clone()
        self._layer_weights_packed = _pack_layer_weights(weights["layer_weights"])
        self._attn_scale         = 1.0 / math.sqrt(HEAD_DIM)
        # Pre-cast lm_head to float32 so step_with_sampling doesn't copy 25 MB each token
        self._lm_head_weight_f32 = self._lm_head_weight.float()

        self._k_cache = torch.zeros(
            NUM_LAYERS, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM,
            dtype=torch.bfloat16, device="cuda",
        )
        self._v_cache = torch.zeros_like(self._k_cache)

        # Scratch buffers (single-token decode, same layout as base Decoder)
        f32  = dict(dtype=torch.float32, device="cuda")
        bf16 = dict(dtype=torch.bfloat16, device="cuda")
        self._hidden      = torch.empty(HIDDEN_SIZE, **bf16)
        self._act         = torch.empty(HIDDEN_SIZE, **f32)
        self._res         = torch.empty(HIDDEN_SIZE, **f32)
        self._q           = torch.empty(Q_SIZE, **f32)
        self._k           = torch.empty(KV_SIZE, **f32)
        self._v           = torch.empty(KV_SIZE, **f32)
        self._attn_out    = torch.empty(Q_SIZE, **f32)
        self._mlp_inter   = torch.empty(INTERMEDIATE_SIZE, **f32)
        self._norm_out    = torch.empty(HIDDEN_SIZE, **f32)
        # bmax: one entry per LDG_LM_NUM_BLOCKS (64 for TTS, small vocab)
        self._bmax_vals   = torch.empty(64, **f32)
        self._bmax_idxs   = torch.empty(64, dtype=torch.int32, device="cuda")
        self._out_token   = torch.empty(1, dtype=torch.int32, device="cuda")

    # ------------------------------------------------------------------
    def _run_decode_op(self, token_id: int) -> None:
        """Run the megakernel decode op; updates KV cache and writes _norm_out."""
        self._decode_op(
            self._out_token,
            token_id,
            self._embed_weight,
            self._layer_weights_packed,
            self._final_norm_weight,
            self._lm_head_weight,
            self._cos_table,
            self._sin_table,
            self._k_cache,
            self._v_cache,
            self._hidden,
            self._act,
            self._res,
            self._q,
            self._k,
            self._v,
            self._attn_out,
            self._mlp_inter,
            self._norm_out,
            self._bmax_vals,
            self._bmax_idxs,
            NUM_LAYERS,
            self._position,
            MAX_SEQ_LEN,
            self._attn_scale,
        )
        self._position += 1

    def step(self, token_id: int) -> int:
        """Decode one token (greedy). Returns the next token id."""
        self._run_decode_op(token_id)
        return self._out_token.item()

    def step_with_sampling(
        self,
        token_id: int,
        temperature: float = 0.9,
        top_p: float = 0.95,
    ) -> int:
        """Decode one token with temperature + top-p nucleus sampling.

        After _run_decode_op, _norm_out holds the final RMSNorm output [HIDDEN_SIZE].
        We recompute logits from it in Python (identical to the kernel's argmax path)
        and apply sampling — no recompilation needed.
        """
        self._run_decode_op(token_id)

        if temperature == 0.0:
            return self._out_token.item()

        logits = self._norm_out.float() @ self._lm_head_weight_f32.T  # [VOCAB_SIZE]
        logits = logits / temperature
        probs  = torch.softmax(logits, dim=-1)

        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            # Mask out tokens past the nucleus
            mask = (cumsum - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-8)
            sampled = sorted_idx[torch.multinomial(sorted_probs, 1)].item()
        else:
            sampled = torch.multinomial(probs, 1).item()

        return sampled

    def get_logits(self) -> torch.Tensor:
        """Return full logits [VOCAB_SIZE] for the last decoded position.

        Only valid immediately after step() or step_with_sampling().
        """
        return self._norm_out.float() @ self._lm_head_weight_f32.T

    def rebuild_audio_rope(self, text_len: int) -> None:
        """No-op: the talker uses standard sequential 1D RoPE for all positions.

        The official Qwen3TTSTalkerRotaryEmbedding always assigns the same
        sequential position to all 3 MRoPE sections (position_ids.expand(3,...)).
        When all sections share the same sequential position, the multi-modal
        interleave reduces to standard 1D RoPE — identical to the base tables.
        Audio tokens at positions text_len, text_len+1, ... correctly use the
        pre-computed base tables without any override.
        """
        pass

    def reset(self):
        self._position = 0
        self._k_cache.zero_()
        self._v_cache.zero_()
        self._cos_table.copy_(self._base_cos_table)
        self._sin_table.copy_(self._base_sin_table)

    @property
    def position(self) -> int:
        return self._position
