"""Full pipeline: text → prefill → talker → batched code_predictor → codec(16 groups) → WAV.

Run: nohup /venv/main/bin/python -m tts_server.test_full_pipeline > /workspace/test_full.log 2>&1 &
"""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import time
import torch

from tts_server.tts_model import (
    MegakernelTalker,
    CODEC_NOTHINK_ID, CODEC_EOS_ID, CODEC_BOS_ID,
    MODEL_NAME,
)
from tts_server.codec import Qwen3TTSCodec, SAMPLES_PER_TOKEN, SAMPLE_RATE
from tts_server.code_predictor import CodePredictor, load_code_predictor_weights
from tts_server.prefill import build_tts_prompt, sequential_prefill
from tts_server.talker_decoder import _SPECIAL_SKIP_IDS, TalkerStream

AUDIO_FPS = SAMPLE_RATE / SAMPLES_PER_TOKEN   # 9.375 Hz actual rate


def estimate_max_frames(text: str, fps: float = AUDIO_FPS,
                        wps: float = 2.5, pad_s: float = 2.0) -> int:
    """Estimate max audio frames from text word count.

    Uses 2.5 words/second + 2 second padding as conservative upper bound.
    """
    words = len(text.split())
    return int((words / wps + pad_s) * fps) + 10


# ─── Load models ─────────────────────────────────────────────────────────────
print("Loading codec...")
codec = Qwen3TTSCodec.from_pretrained()

print("\nLoading talker...")
talker = MegakernelTalker(verbose=True)

print("\nLoading code_predictor...")
t0 = time.perf_counter()
cp_w = load_code_predictor_weights(MODEL_NAME)
predictor = CodePredictor(cp_w, device="cuda")
print(f"  loaded in {time.perf_counter()-t0:.1f}s")

# ─── Prefill ─────────────────────────────────────────────────────────────────
TEXT = "Hello, how are you today? I hope everything is going well."
print(f"\nText: '{TEXT}'")

MAX_FRAMES = estimate_max_frames(TEXT)
print(f"Estimated max frames: {MAX_FRAMES}  ({MAX_FRAMES/AUDIO_FPS:.1f}s)")

prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
print(f"Prompt: {len(prompt_ids)} tokens")

t0 = time.perf_counter()
sequential_prefill(talker, prompt_ids)
print(f"Prefill: {(time.perf_counter()-t0)*1000:.0f}ms, position={talker.position}")

# ─── Phase 1: Collect all group-0 tokens + talker hiddens ────────────────────
print(f"\nPhase 1: Talker decode (max {MAX_FRAMES} audio frames)...")

group0_tokens  = []
talker_hiddens = []
group0_embeds  = []

# EOS probability tracking (first 30 steps)
eos_probs = []

# Seed with BOS_codec: replicates official last prefill position
tok = CODEC_BOS_ID
t0 = time.perf_counter()

for step in range(MAX_FRAMES + 50):
    tok = talker.step_with_sampling(tok, temperature=0.9, top_p=0.95)

    if tok == CODEC_EOS_ID:
        print(f"  EOS at step {step}")
        break

    # Track EOS probability for first 30 steps
    if step < 30:
        logits = talker.get_logits()
        probs = torch.softmax(logits, dim=-1)
        eos_probs.append(probs[CODEC_EOS_ID].item())

    if tok in _SPECIAL_SKIP_IDS or tok >= 2048:
        continue

    group0_tokens.append(tok)
    talker_hiddens.append(talker._norm_out.clone())
    group0_embeds.append(talker._embed_weight[tok].float())

    if len(group0_tokens) >= MAX_FRAMES:
        print(f"  Reached max_frames={MAX_FRAMES} at step {step+1}")
        break

n = len(group0_tokens)
talker_ms = (time.perf_counter() - t0) * 1000
print(f"  {n} audio frames in {talker_ms:.0f}ms ({n/talker_ms*1000:.1f} tok/s)")
print(f"  unique group-0: {len(set(group0_tokens))}")
print(f"  audio duration: {n/AUDIO_FPS:.2f}s")
print(f"  sample tokens: {group0_tokens[:20]}")
if eos_probs:
    print(f"  EOS prob first 30 steps: max={max(eos_probs):.5f}, "
          f"mean={sum(eos_probs)/len(eos_probs):.5f}")

if not group0_tokens:
    print("ERROR: no audio frames generated")
    sys.exit(1)

# ─── Phase 2: Batch code_predictor for groups 1-15 ───────────────────────────
print("\nPhase 2: Batched code_predictor (groups 1-15)...")
past_h_tensor = torch.stack(talker_hiddens, dim=0)
g0_emb_tensor = torch.stack(group0_embeds, dim=0)

t0 = time.perf_counter()
all_groups = predictor.predict_all_frames(
    past_h_tensor, g0_emb_tensor,
    temperature=0.8, top_p=0.8,
)
cp_ms = (time.perf_counter() - t0) * 1000
print(f"  {n} frames × 15 groups in {cp_ms:.0f}ms ({n*15/cp_ms*1000:.0f} tok/s)")
print(f"  groups 1-5 for frame 0: {[g[0] for g in all_groups[:5]]}")

# ─── Phase 3: Codec decode with all 16 groups ────────────────────────────────
print("\nPhase 3: Codec decode (all 16 RVQ groups)...")

groups_1_15 = all_groups

t0 = time.perf_counter()
pcm_full = codec.decode_batch_with_groups(group0_tokens, groups_1_15)
codec_ms = (time.perf_counter() - t0) * 1000

arr = torch.frombuffer(bytearray(pcm_full), dtype=torch.int16)
max_amp = arr.abs().max().item()
rms_val = arr.float().pow(2).mean().sqrt().item()
print(f"  16 groups: {len(pcm_full)} bytes in {codec_ms:.0f}ms")
print(f"  max={max_amp}/32767 ({max_amp/327.67:.1f}%), RMS={rms_val:.0f}")

wav_full = TalkerStream.pcm_to_wav(pcm_full)
with open("/workspace/test_full_pipeline.wav", "wb") as f:
    f.write(wav_full)
print(f"  saved → /workspace/test_full_pipeline.wav  ({n/AUDIO_FPS:.2f}s)")

# ─── Comparison: group-0 only ─────────────────────────────────────────────────
print("\nComparison: group-0 only codec decode...")
pcm_g0 = codec.decode_batch(group0_tokens)
arr0 = torch.frombuffer(bytearray(pcm_g0), dtype=torch.int16)
print(f"  1 group: max={arr0.abs().max().item()}/32767 "
      f"({arr0.abs().max().item()/327.67:.1f}%), RMS={arr0.float().pow(2).mean().sqrt().item():.0f}")
wav0 = TalkerStream.pcm_to_wav(pcm_g0)
with open("/workspace/test_g0only.wav", "wb") as f:
    f.write(wav0)
print("  saved → /workspace/test_g0only.wav")

print("\nDONE")
