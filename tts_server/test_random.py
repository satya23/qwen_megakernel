"""Diagnostic: test TTS kernel with random weights to isolate crash source."""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import struct
import math
import torch

# Build TTS extension (use cached if available)
from tts_server.build_tts import get_tts_extension
print("Loading TTS extension...")
get_tts_extension()
print("Extension loaded.")

NUM_LAYERS        = 28
NUM_Q_HEADS       = 16
NUM_KV_HEADS      = 8
HEAD_DIM          = 128
HIDDEN_SIZE       = 2048
INTERMEDIATE_SIZE = 6144
Q_SIZE            = NUM_Q_HEADS * HEAD_DIM   # 2048
KV_SIZE           = NUM_KV_HEADS * HEAD_DIM  # 1024
MAX_SEQ_LEN       = 2048
VOCAB_SIZE        = 3072
ROPE_THETA        = 1000000.0

print("Allocating random weights...")

n_ptrs = 11
layer_weights = []
for i in range(NUM_LAYERS):
    layer_weights.extend([
        torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.randn(Q_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.randn(KV_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.randn(KV_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.ones(HEAD_DIM, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.ones(HEAD_DIM, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.randn(HIDDEN_SIZE, Q_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.randn(INTERMEDIATE_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.randn(INTERMEDIATE_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
        torch.randn(HIDDEN_SIZE, INTERMEDIATE_SIZE, dtype=torch.bfloat16, device="cuda").contiguous(),
    ])

buf = bytearray(NUM_LAYERS * n_ptrs * 8)
for i in range(NUM_LAYERS):
    for j in range(n_ptrs):
        ptr = layer_weights[i * n_ptrs + j].data_ptr()
        struct.pack_into("Q", buf, (i * n_ptrs + j) * 8, ptr)
layer_weights_packed = torch.frombuffer(buf, dtype=torch.uint8).cuda()

embed_weight    = torch.randn(VOCAB_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous()
final_norm      = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous()
lm_head         = torch.randn(VOCAB_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda").contiguous()

inv_freq  = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
positions = torch.arange(MAX_SEQ_LEN, dtype=torch.float32)
freqs     = torch.outer(positions, inv_freq)
cos_table = torch.cos(freqs).repeat(1, 2).to(torch.bfloat16).cuda().contiguous()
sin_table = torch.sin(freqs).repeat(1, 2).to(torch.bfloat16).cuda().contiguous()

k_cache   = torch.zeros(NUM_LAYERS, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM,
                        dtype=torch.bfloat16, device="cuda")
v_cache   = torch.zeros_like(k_cache)
hidden    = torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
act       = torch.empty(HIDDEN_SIZE, dtype=torch.float32, device="cuda")
res       = torch.empty(HIDDEN_SIZE, dtype=torch.float32, device="cuda")
q         = torch.empty(Q_SIZE,      dtype=torch.float32, device="cuda")
k         = torch.empty(KV_SIZE,     dtype=torch.float32, device="cuda")
v         = torch.empty(KV_SIZE,     dtype=torch.float32, device="cuda")
attn_out  = torch.empty(Q_SIZE,      dtype=torch.float32, device="cuda")
mlp_inter = torch.empty(INTERMEDIATE_SIZE, dtype=torch.float32, device="cuda")
norm_out  = torch.empty(HIDDEN_SIZE, dtype=torch.float32, device="cuda")
bmax_vals = torch.empty(64,          dtype=torch.float32, device="cuda")
bmax_idxs = torch.empty(64,          dtype=torch.int32,   device="cuda")
out_token = torch.empty(1,           dtype=torch.int32,   device="cuda")

print("Shapes verified:")
print(f"  embed_weight: {embed_weight.shape}, lm_head: {lm_head.shape}")
print(f"  k_cache: {k_cache.shape}")
print(f"  Layer 0 q_proj: {layer_weights[1].shape}")

decode_op = torch.ops.qwen_megakernel_tts_C.decode

attn_scale = 1.0 / math.sqrt(HEAD_DIM)

print("\nRunning step 0 with random weights (token=2155)...")
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
try:
    decode_op(
        out_token, 2155,
        embed_weight, layer_weights_packed,
        final_norm, lm_head,
        cos_table, sin_table,
        k_cache, v_cache,
        hidden, act, res, q, k, v, attn_out, mlp_inter, norm_out,
        bmax_vals, bmax_idxs,
        NUM_LAYERS, 0, MAX_SEQ_LEN, attn_scale,
    )
    tok = out_token.item()
    print(f"SUCCESS! Token: {tok}")
except Exception as e:
    print(f"FAILED: {e}")
    sys.exit(1)

print("\nRunning step 1 with random weights (token=tok)...")
try:
    decode_op(
        out_token, tok,
        embed_weight, layer_weights_packed,
        final_norm, lm_head,
        cos_table, sin_table,
        k_cache, v_cache,
        hidden, act, res, q, k, v, attn_out, mlp_inter, norm_out,
        bmax_vals, bmax_idxs,
        NUM_LAYERS, 1, MAX_SEQ_LEN, attn_scale,
    )
    tok2 = out_token.item()
    print(f"SUCCESS! Token: {tok2}")
except Exception as e:
    print(f"FAILED: {e}")
    sys.exit(1)

print("\nAll tests passed with random weights!")
