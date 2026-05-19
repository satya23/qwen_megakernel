"""JIT compilation of the megakernel for Qwen3-TTS talker decoder.

Talker architecture (confirmed from weight shapes in model.safetensors):
  - num_hidden_layers: 28    (same as 0.6B)
  - hidden_size:       2048  (2× larger than 0.6B's 1024)
  - intermediate_size: 6144  (gate_proj shape [6144, 2048])
  - num_q_heads:       16    (q_proj shape [2048, 2048])
  - num_kv_heads:      8     (k_proj shape [1024, 2048] → KV_SIZE=1024)
  - head_dim:          128   (same)
  - vocab_size:        3072  (codec_head shape [3072, 2048])
  - rope_theta:        1000000

Two constants differ from the 0.6B defaults:
  HIDDEN_SIZE, INTERMEDIATE_SIZE.
NUM_KV_HEADS stays at 8 — no flag needed (matches kernel default).
"""

import os
from torch.utils.cpp_extension import load

_module = None
_DIR = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_DIR, "../csrc")

# ---------------------------------------------------------------------------
# Talker-specific shape overrides passed to the kernel as preprocessor defines.
# The defaults in kernel.cu are the 0.6B values; we override only what changed.
# ---------------------------------------------------------------------------

# Confirmed from codec_head.weight shape [3072, 2048] in model.safetensors
TALKER_VOCAB_SIZE = 3072

TTS_KERNEL_FLAGS = [
    # Shape overrides (only what differs from 0.6B defaults)
    "-DLDG_HIDDEN_SIZE=2048",          # 2× larger than 0.6B's 1024
    "-DLDG_INTERMEDIATE_SIZE=6144",    # 2× larger than 0.6B's 3072

    # NUM_KV_HEADS stays at 8 — no flag needed (matches kernel default)

    f"-DLDG_VOCAB_SIZE_OVERRIDE={TALKER_VOCAB_SIZE}",  # 3072 vs 151936

    # Thread-block tuning: 128 blocks × 512 threads still fits sm_120.
    # With 2× hidden size, each block does 2× the work — same block count
    # keeps GPU fully saturated.
    "-DLDG_NUM_BLOCKS=128",
    "-DLDG_BLOCK_SIZE=512",

    # LM-head: vocab is 3072 (50× smaller than text), so far fewer blocks.
    "-DLDG_LM_NUM_BLOCKS=64",
    "-DLDG_LM_BLOCK_SIZE=256",
    "-DLDG_LM_ROWS_PER_WARP=4",

    # Prefetch knobs — keep the same as 0.6B (they remain beneficial)
    "-DLDG_ATTN_BLOCKS=16",
    "-DLDG_PREFETCH_QK=0",
    "-DLDG_PREFETCH_DOWN=1",
    "-DLDG_PREFETCH_THREAD_STRIDE=10",
    "-DLDG_PREFETCH_ELEM_STRIDE=1",
    "-DLDG_PREFETCH_BLOCK_STRIDE=1",
    "-DLDG_PREFETCH_GATE=1",
    "-DLDG_PREFETCH_UP=1",
    "-DLDG_USE_UINT4",
    "-DLDG_ATTENTION_VEC4",
    "-DLDG_WEIGHT_LDCS",
    "-DLDG_MLP_SMEM",
]

CUDA_FLAGS = [
    "-O3",
    "--use_fast_math",
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "-arch=sm_120a",   # RTX 5090 / Blackwell
    f"-I{_CSRC}",
] + TTS_KERNEL_FLAGS


def get_tts_extension():
    """Build (or return cached) the TTS megakernel extension.

    This compiles the same kernel.cu as the base package but with talker-
    specific -D overrides.  The resulting torch library is registered as
    'qwen_megakernel_tts_C' to avoid name collision with the 0.6B build.
    """
    global _module
    if _module is not None:
        return _module

    _module = load(
        name="qwen_megakernel_tts_C",
        sources=[
            os.path.join(_CSRC, "torch_bindings.cpp"),
            os.path.join(_CSRC, "kernel.cu"),
        ],
        extra_cuda_cflags=CUDA_FLAGS,
        extra_cflags=[f"-I{_CSRC}"],
        verbose=False,
    )
    return _module
