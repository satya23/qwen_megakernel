"""Discover the natural greedy startup sequence for the talker.

This feeds each greedy token back as the next input (no teacher forcing,
no skipping special tokens) and shows the full probability distribution at
each step.  Run for 20-30 steps to discover the correct startup sequence.

Run: nohup /venv/main/bin/python -m tts_server.test_greedy_startup > /workspace/test_startup.log 2>&1 &
"""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
from tts_server.tts_model import (
    MegakernelTalker,
    CODEC_NOTHINK_ID, CODEC_EOS_ID, CODEC_BOS_ID, CODEC_LANGUAGE_ENGLISH,
    CODEC_THINK_ID,
    MODEL_NAME,
)
from tts_server.prefill import build_tts_prompt, sequential_prefill

print("Loading talker...")
talker = MegakernelTalker(verbose=True)

# Known special token names for readability
SPECIAL_NAMES = {
    2148: "PAD", 2149: "BOS", 2150: "EOS", 2154: "THINK",
    2155: "NOTHINK", 2156: "THINK_BOS", 2157: "THINK_EOS",
    2050: "EN", 2055: "ZH", 2053: "DE", 2054: "ES",
    2058: "JA", 2061: "FR", 2064: "KO", 2069: "RU",
    2070: "IT", 2071: "PT", 2062: "SC", 2074: "BJ",
}

def tok_name(t):
    if t in SPECIAL_NAMES:
        return SPECIAL_NAMES[t]
    if t >= 2861 and t <= 3066:
        return f"SPK{t}"
    if t >= 2048:
        return f"UNK{t}"
    return str(t)


TEXT = "Hello, how are you?"
print(f"\nText: '{TEXT}'")
prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
talker.reset()
sequential_prefill(talker, prompt_ids)
print(f"Prefill done. Position={talker.position}")

print("\n=== Greedy startup (no teacher forcing, no skipping) ===")
print(f"{'Step':>4} | {'Input':>12} | {'Output':>12} | Top-5 tokens")
print(f"-----|-------------|-------------|-------------")

# Try several different starting tokens to see which gives clean audio
for start_tok in [CODEC_BOS_ID, CODEC_NOTHINK_ID, CODEC_LANGUAGE_ENGLISH]:
    print(f"\n--- Starting with {tok_name(start_tok)}({start_tok}) ---")
    talker.reset()
    sequential_prefill(talker, prompt_ids)

    tok = start_tok
    for step in range(25):
        out = talker.step(tok)  # greedy
        logits = talker.get_logits()
        probs = torch.softmax(logits, dim=-1)
        top5 = probs.topk(5)
        top5_str = " ".join(
            f"{tok_name(i.item())}({p.item():.3f})"
            for i, p in zip(top5.indices, top5.values)
        )
        print(f"  {step+1:3d} | {tok_name(tok):>12}({tok:4d}) | {tok_name(out):>12}({out:4d}) | {top5_str}")

        if out == CODEC_EOS_ID:
            print("  EOS!")
            break

        tok = out  # feed greedy output back

print("\nDONE")
