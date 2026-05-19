"""End-to-end test: load real Qwen3-TTS talker weights, generate audio tokens."""
import sys
import os
sys.path.insert(0, '/workspace/qwen_megakernel')

import torch

from tts_server.tts_model import (
    MegakernelTalker,
    CODEC_BOS_ID, CODEC_EOS_ID, CODEC_NOTHINK_ID,
)

MAX_NEW_TOKENS = 100

print("Loading real Qwen3-TTS talker weights (this may take a minute)...")
talker = MegakernelTalker(verbose=True)
print(f"Talker ready at position {talker.position}")

print(f"\nStarting generation from CODEC_NOTHINK_ID={CODEC_NOTHINK_ID}...")
tokens = []
token = CODEC_NOTHINK_ID
for i in range(MAX_NEW_TOKENS):
    next_tok = talker.step(token)
    tokens.append(next_tok)
    print(f"  step {i:3d}: {token} -> {next_tok}")
    if next_tok == CODEC_EOS_ID:
        print(f"  EOS reached at step {i}")
        break
    token = next_tok

print(f"\nGenerated {len(tokens)} tokens: {tokens[:20]}{'...' if len(tokens) > 20 else ''}")
print("SUCCESS - megakernel works with real TTS weights!")
