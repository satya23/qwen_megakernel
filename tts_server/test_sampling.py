"""Diagnostic + sampling test for Qwen3-TTS pipeline.

Tests text_projection fix in sequential_prefill and temperature sampling.
Run with: nohup /venv/main/bin/python -m tts_server.test_sampling > /workspace/test_sampling.log 2>&1 &
"""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
import torch.nn.functional as F
import time

from tts_server.tts_model import (
    MegakernelTalker,
    CODEC_NOTHINK_ID, CODEC_EOS_ID,
)
from tts_server.codec import Qwen3TTSCodec
from tts_server.prefill import build_tts_prompt, sequential_prefill
from tts_server.talker_decoder import _SPECIAL_SKIP_IDS, TalkerStream

# ─── Load models ─────────────────────────────────────────────────────────────
print("Loading codec...")
codec = Qwen3TTSCodec.from_pretrained()

print("\nLoading talker...")
t0 = time.perf_counter()
talker = MegakernelTalker(verbose=True)
print(f"Loaded in {time.perf_counter()-t0:.1f}s")

has_text_proj = talker._text_proj_fc1_w is not None
print(f"text_projection available: {has_text_proj}")

TEXT = "Hello, how are you today?"
prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
print(f"\nPrompt '{TEXT}': {len(prompt_ids)} tokens")

# ─── Helper ───────────────────────────────────────────────────────────────────
def run_decode(talker, seed_tok, max_steps=300, temperature=0.0, top_p=0.95, label=""):
    audio_tokens = []
    tok = seed_tok
    t0 = time.perf_counter()
    for step in range(max_steps):
        if temperature == 0.0:
            tok = talker.step(tok)
        else:
            tok = talker.step_with_sampling(tok, temperature=temperature, top_p=top_p)

        if tok == CODEC_EOS_ID:
            print(f"  [{label}] EOS at step {step}")
            break
        if tok in _SPECIAL_SKIP_IDS or tok >= 2048:
            continue
        audio_tokens.append(tok)

    ms = (time.perf_counter() - t0) * 1000
    n = len(audio_tokens)
    uniq = len(set(audio_tokens))
    print(f"  [{label}] {n} tokens, {uniq} unique, {ms:.0f}ms "
          f"({n/ms*1000:.0f} tok/s if n else 0)")
    if n > 0:
        print(f"    sample: {audio_tokens[:30]}")
    return audio_tokens


# ─── Test 1: Greedy, WITH text_projection (new) ──────────────────────────────
print("\n" + "=" * 60)
print("TEST 1: Greedy decode WITH text_projection")
print("=" * 60)
talker.reset()
sequential_prefill(talker, prompt_ids)
print(f"Position: {talker.position}")
tokens_tp_greedy = run_decode(talker, CODEC_NOTHINK_ID, max_steps=100,
                               temperature=0.0, label="greedy+tp")

# ─── Test 2: Temperature sampling, WITH text_projection ──────────────────────
print("\n" + "=" * 60)
print("TEST 2: Temperature sampling T=0.9 WITH text_projection")
print("=" * 60)
talker.reset()
sequential_prefill(talker, prompt_ids)
tokens_tp_sample = run_decode(talker, CODEC_NOTHINK_ID, max_steps=300,
                               temperature=0.9, top_p=0.95, label="sample+tp")

# ─── Test 3: WITHOUT text_projection (baseline comparison) ───────────────────
if has_text_proj:
    print("\n" + "=" * 60)
    print("TEST 3: Greedy decode WITHOUT text_projection (backup)")
    print("=" * 60)
    # Temporarily disable text_projection
    _saved = (talker._text_proj_fc1_w, talker._text_proj_fc2_w)
    talker._text_proj_fc1_w = None
    talker._text_proj_fc2_w = None

    talker.reset()
    sequential_prefill(talker, prompt_ids)
    tokens_ntp_greedy = run_decode(talker, CODEC_NOTHINK_ID, max_steps=100,
                                    temperature=0.0, label="greedy-notp")

    talker._text_proj_fc1_w, talker._text_proj_fc2_w = _saved

# ─── Codec decode + WAV output ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CODEC DECODE")
print("=" * 60)

for label, tokens in [
    ("greedy_tp", tokens_tp_greedy),
    ("sample_tp", tokens_tp_sample),
]:
    if not tokens:
        print(f"  [{label}] no tokens")
        continue
    t0 = time.perf_counter()
    pcm = codec.decode_batch(tokens)
    ms = (time.perf_counter() - t0) * 1000
    arr = torch.frombuffer(pcm, dtype=torch.int16)
    max_amp = arr.abs().max().item()
    rms = arr.float().pow(2).mean().sqrt().item()
    print(f"  [{label}] {len(pcm)} bytes, {ms:.0f}ms codec")
    print(f"    max={max_amp}/32767 ({max_amp/32767*100:.1f}%), RMS={rms:.0f}")

    wav = TalkerStream.pcm_to_wav(pcm)
    out = f"/workspace/test_{label}.wav"
    with open(out, "wb") as f:
        f.write(wav)
    print(f"    saved → {out}")

print("\nDONE")
