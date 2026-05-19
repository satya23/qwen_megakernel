"""End-to-end TTS test: text → sequential_prefill → megakernel decode → WAV."""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import time

from tts_server.tts_model import MegakernelTalker, CODEC_NOTHINK_ID, CODEC_EOS_ID
from tts_server.codec import Qwen3TTSCodec
from tts_server.prefill import build_tts_prompt, sequential_prefill
from tts_server.talker_decoder import _SPECIAL_SKIP_IDS, TalkerStream

print("Loading TTS talker...")
t0 = time.perf_counter()
talker = MegakernelTalker(verbose=True)
print(f"Talker loaded in {time.perf_counter()-t0:.1f}s")

print("\nLoading codec...")
t0 = time.perf_counter()
codec = Qwen3TTSCodec.from_pretrained()
print(f"Codec loaded in {time.perf_counter()-t0:.1f}s")

TEXT = "Hello, how are you today?"
print(f"\nSynthesizing: '{TEXT}'")

# Build the TTS chat template prompt
prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
print(f"Prompt: {len(prompt_ids)} tokens, first 10: {prompt_ids[:10]}")

# Run sequential prefill: embeds text tokens with talker.text_embedding,
# runs all 28 talker layers in PyTorch, fills k_cache/v_cache
print(f"\nRunning sequential prefill ({len(prompt_ids)} tokens)...")
t0 = time.perf_counter()
sequential_prefill(talker, prompt_ids)
prefill_ms = (time.perf_counter() - t0) * 1000
print(f"Prefill done in {prefill_ms:.0f} ms — talker at position {talker.position}")

# Megakernel autoregressive decode
print("\nRunning megakernel decode...")
audio_tokens = []
tok = CODEC_NOTHINK_ID
MAX_TOKENS = 300   # ~23 seconds at 13 Hz
t0 = time.perf_counter()

for step in range(MAX_TOKENS):
    tok = talker.step(tok)

    if tok == CODEC_EOS_ID:
        print(f"  EOS at step {step}")
        break

    if tok in _SPECIAL_SKIP_IDS or tok >= 2048:
        continue

    audio_tokens.append(tok)
    if step < 10:
        print(f"  step {step:3d}: audio token {tok}")

decode_ms = (time.perf_counter() - t0) * 1000
n = len(audio_tokens)
print(f"\nGenerated {n} audio tokens in {decode_ms:.0f} ms")
if n > 0:
    print(f"  tok/s: {n / decode_ms * 1000:.0f}")
    print(f"  expected audio: ~{n / 13:.1f}s")
    print(f"  sample tokens: {audio_tokens[:20]}")

if not audio_tokens:
    print("ERROR: No audio tokens generated")
    sys.exit(1)

# Decode audio tokens → PCM
print("\nDecoding audio via codec...")
t0 = time.perf_counter()
pcm = codec.decode_batch(audio_tokens)
codec_ms = (time.perf_counter() - t0) * 1000
print(f"Codec done in {codec_ms:.0f} ms — {len(pcm)} PCM bytes")

# Save WAV
wav = TalkerStream.pcm_to_wav(pcm)
out_path = "/workspace/test_e2e.wav"
with open(out_path, "wb") as f:
    f.write(wav)
print(f"Saved {len(wav)} bytes → {out_path}")
print("\nSUCCESS! Full pipeline: text → prefill → megakernel → codec → WAV")
