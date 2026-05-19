"""Diagnose what tokens the talker generates step-by-step.

Shows every token (not just audio) so we can see if language/BOS tokens appear.
Also tests codec with random tokens to check if codec itself is working.

Run: nohup /venv/main/bin/python -m tts_server.test_token_diagnostics > /workspace/test_diag.log 2>&1 &
"""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import time
import torch

from tts_server.tts_model import (
    MegakernelTalker, CODEC_NOTHINK_ID, CODEC_EOS_ID, CODEC_BOS_ID,
    CODEC_PAD_ID, CODEC_THINK_ID, MODEL_NAME,
)
from tts_server.codec import Qwen3TTSCodec
from tts_server.prefill import build_tts_prompt, sequential_prefill
from tts_server.talker_decoder import TalkerStream

CODEC_LANG_EN = 2050   # English language token from config

# ─── Load models ─────────────────────────────────────────────────────────────
print("Loading codec...")
codec = Qwen3TTSCodec.from_pretrained()

print("\nLoading talker...")
talker = MegakernelTalker(verbose=True)

# ─── Part A: Codec sanity test ────────────────────────────────────────────────
print("\n=== PART A: CODEC SANITY TEST ===")

# Test with fixed tokens
for test_toks in [
    [0] * 50,
    [1000] * 50,
    list(range(50)),
    [int(x) for x in torch.randint(0, 2048, (50,)).tolist()],
]:
    pcm = codec.decode_batch(test_toks)
    arr = torch.frombuffer(bytearray(pcm), dtype=torch.int16)
    print(f"  tok sample={test_toks[:3]}...: max={arr.abs().max().item()}/32767 "
          f"({arr.abs().max().item()/327.67:.1f}%), rms={arr.float().pow(2).mean().sqrt().item():.0f}")

# ─── Part B: Raw token sequence ───────────────────────────────────────────────
print("\n=== PART B: RAW TOKEN SEQUENCE ===")
TEXT = "Hello, how are you today?"
prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
print(f"Prompt: {len(prompt_ids)} tokens, last 5: {prompt_ids[-5:]}")

talker.reset()
sequential_prefill(talker, prompt_ids)
print(f"Prefill done, position={talker.position}")

# Show every token for first 60 steps
tok = CODEC_NOTHINK_ID
all_toks = []
print("\nFirst 60 raw tokens (before filtering):")
for step in range(60):
    tok = talker.step_with_sampling(tok, temperature=0.9, top_p=0.95)
    all_toks.append(tok)
    kind = "AUDIO" if tok < 2048 else f"SPECIAL({tok})"
    print(f"  step {step+1:02d}: tok={tok} ({kind})")
    if tok == CODEC_EOS_ID:
        print("  → EOS!")
        break

audio_before_first_lang = sum(1 for t in all_toks if t < 2048 and all_toks.index(t) < next((i for i, t2 in enumerate(all_toks) if t2 == CODEC_LANG_EN), len(all_toks)))
print(f"\nLang-EN (2050) appeared: {all_toks.count(CODEC_LANG_EN)} times")
print(f"CODEC_BOS (2149) appeared: {all_toks.count(CODEC_BOS_ID)} times")
print(f"Audio tokens in first 60: {sum(1 for t in all_toks if t < 2048)}")

# ─── Part C: Test with forced language token seed ─────────────────────────────
print("\n=== PART C: FORCED LANG TOKEN ===")
talker.reset()
sequential_prefill(talker, prompt_ids)

# Force: NOTHINK → LANG_EN → start collecting audio
tok = CODEC_NOTHINK_ID
group0_tokens = []

for step in range(400):
    tok = talker.step_with_sampling(tok, temperature=0.9, top_p=0.95)

    if tok == CODEC_EOS_ID:
        print(f"  EOS at step {step}")
        break

    # Inject language token at position 1 if model didn't generate it
    if step == 0 and tok != CODEC_LANG_EN:
        print(f"  Model generated {tok} after NOTHINK (expected LANG_EN=2050). Forcing LANG_EN.")
        tok = CODEC_LANG_EN
        talker.step(tok)  # consume LANG_EN position
        continue

    if tok >= 2048:
        print(f"  step {step}: special {tok}")
        continue

    group0_tokens.append(tok)
    if len(group0_tokens) >= 200:
        break

n = len(group0_tokens)
print(f"  Collected {n} audio tokens, unique: {len(set(group0_tokens))}")

if n > 0:
    pcm = codec.decode_batch(group0_tokens)
    arr = torch.frombuffer(bytearray(pcm), dtype=torch.int16)
    print(f"  Amplitude: max={arr.abs().max().item()}/32767 ({arr.abs().max().item()/327.67:.1f}%)")
    wav = TalkerStream.pcm_to_wav(pcm)
    with open("/workspace/test_forced_lang.wav", "wb") as f:
        f.write(wav)
    print("  Saved → /workspace/test_forced_lang.wav")

print("\nDONE")
