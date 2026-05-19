"""Full pipeline with Qwen3-1.7B thinker for proper text conditioning.

Run: nohup /venv/main/bin/python -m tts_server.test_with_thinker > /workspace/test_thinker.log 2>&1 &
"""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["HF_HOME"] = "/workspace/.hf_home"

import time
import torch

from tts_server.tts_model import (
    MegakernelTalker,
    CODEC_NOTHINK_ID, CODEC_EOS_ID,
    MODEL_NAME,
)
from tts_server.codec import Qwen3TTSCodec
from tts_server.code_predictor import CodePredictor, load_code_predictor_weights
from tts_server.prefill import build_tts_prompt, batched_prefill
from tts_server.talker_decoder import _SPECIAL_SKIP_IDS, TalkerStream

THINKER_MODEL = "Qwen/Qwen3-1.7B"

# ─── Load models ─────────────────────────────────────────────────────────────
print("Loading codec...")
codec = Qwen3TTSCodec.from_pretrained()

print("\nLoading talker...")
talker = MegakernelTalker(verbose=True)

print("\nLoading code_predictor...")
cp_w = load_code_predictor_weights(MODEL_NAME)
predictor = CodePredictor(cp_w, device="cuda")

print(f"\nLoading thinker ({THINKER_MODEL})...")
t0 = time.perf_counter()
from transformers import AutoModelForCausalLM, AutoTokenizer
thinker = AutoModelForCausalLM.from_pretrained(
    THINKER_MODEL,
    dtype=torch.bfloat16,
    device_map="cuda",
)
thinker.eval()
print(f"  loaded in {time.perf_counter()-t0:.1f}s")
print(f"  thinker hidden_size: {thinker.config.hidden_size}")
print(f"  thinker num_layers:  {thinker.config.num_hidden_layers}")

# ─── Prefill with thinker ─────────────────────────────────────────────────────
TEXT = "Hello, how are you today? I hope everything is going well."
print(f"\nText: '{TEXT}'")

prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
print(f"Prompt: {len(prompt_ids)} tokens")

t0 = time.perf_counter()
batched_prefill(thinker, talker, prompt_ids)
prefill_ms = (time.perf_counter() - t0) * 1000
print(f"Prefill (thinker): {prefill_ms:.0f}ms, position={talker.position}")

# Optionally free thinker GPU memory (large model)
# del thinker; torch.cuda.empty_cache()

# ─── Phase 1: Talker decode ───────────────────────────────────────────────────
print("\nPhase 1: Talker decode...")
MAX_FRAMES = 300

group0_tokens  = []
talker_hiddens = []
group0_embeds  = []

tok = CODEC_NOTHINK_ID
t0 = time.perf_counter()

for step in range(MAX_FRAMES + 100):
    tok = talker.step_with_sampling(tok, temperature=0.9, top_p=0.95)

    if tok == CODEC_EOS_ID:
        print(f"  EOS at step {step}")
        break

    if tok in _SPECIAL_SKIP_IDS or tok >= 2048:
        continue

    group0_tokens.append(tok)
    talker_hiddens.append(talker._hidden.float().clone())
    group0_embeds.append(talker._embed_weight[tok].float())

    if len(group0_tokens) >= MAX_FRAMES:
        break

n = len(group0_tokens)
talker_ms = (time.perf_counter() - t0) * 1000
print(f"  {n} frames in {talker_ms:.0f}ms ({n/talker_ms*1000:.0f} tok/s)")
print(f"  unique group-0: {len(set(group0_tokens))}")
print(f"  sample: {group0_tokens[:20]}")

if not group0_tokens:
    print("ERROR: no audio frames generated")
    sys.exit(1)

# ─── Phase 2: Code predictor ──────────────────────────────────────────────────
print("\nPhase 2: Batched code_predictor...")
past_h = torch.stack(talker_hiddens, dim=0)
g0_emb = torch.stack(group0_embeds, dim=0)

t0 = time.perf_counter()
all_groups = predictor.predict_all_frames(past_h, g0_emb, temperature=0.8, top_p=0.8)
cp_ms = (time.perf_counter() - t0) * 1000
print(f"  {n}×15 groups in {cp_ms:.0f}ms ({n*15/cp_ms*1000:.0f} tok/s)")

# ─── Phase 3: Codec decode ────────────────────────────────────────────────────
print("\nPhase 3: Codec decode (16 groups)...")
t0 = time.perf_counter()
pcm = codec.decode_batch_with_groups(group0_tokens, all_groups)
codec_ms = (time.perf_counter() - t0) * 1000

arr = torch.frombuffer(bytearray(pcm), dtype=torch.int16)
max_amp = arr.abs().max().item()
rms_val = arr.float().pow(2).mean().sqrt().item()
print(f"  {len(pcm)} bytes in {codec_ms:.0f}ms")
print(f"  max={max_amp}/32767 ({max_amp/327.67:.1f}%), RMS={rms_val:.0f}")

wav = TalkerStream.pcm_to_wav(pcm)
with open("/workspace/test_thinker.wav", "wb") as f:
    f.write(wav)
print("  saved → /workspace/test_thinker.wav")

# Group-0 only comparison
pcm0 = codec.decode_batch(group0_tokens)
arr0 = torch.frombuffer(bytearray(pcm0), dtype=torch.int16)
wav0 = TalkerStream.pcm_to_wav(pcm0)
with open("/workspace/test_thinker_g0.wav", "wb") as f:
    f.write(wav0)
print(f"  g0-only: max={arr0.abs().max().item()}/32767 "
      f"({arr0.abs().max().item()/327.67:.1f}%), saved → /workspace/test_thinker_g0.wav")

print("\nDONE")
