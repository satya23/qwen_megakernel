"""Diagnose and fix the codec.

Steps:
  1. Inspect the official speech_tokenizer interface
  2. Decode our tokens through the official decoder
  3. Identify the bug in our custom Qwen3TTSCodec
  4. Save working audio to /workspace/codec_fix_test.wav

Run:
  cd /workspace && /venv/main/bin/python -m tts_server.test_codec_fix 2>&1 | tee /workspace/codec_fix_test.log
"""
import sys, struct, math
sys.path.insert(0, '/workspace/qwen_megakernel')

import torch
import torch.nn.functional as F

MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
TEXT = "Hello, how are you today?"

def pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    n = len(pcm) // 2
    hdr = struct.pack('<4sI4s4sIHHIIHH4sI',
        b'RIFF', 36 + len(pcm), b'WAVE',
        b'fmt ', 16, 1, 1, rate, rate*2, 2, 16, b'data', len(pcm))
    return hdr + pcm

# ─────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1: Inspect official speech_tokenizer interface")
print("=" * 70)

from qwen_tts import Qwen3TTSModel
wrapper = Qwen3TTSModel.from_pretrained(MODEL_NAME)
st = wrapper.model.speech_tokenizer

print(f"  speech_tokenizer type: {type(st)}")
print(f"  speech_tokenizer dir: {[m for m in dir(st) if not m.startswith('_')]}")

# Try to find the decode method
for method_name in ['decode', 'decode_code', 'detokenize', 'forward']:
    if hasattr(st, method_name):
        import inspect
        sig = inspect.signature(getattr(st, method_name))
        print(f"  method: {method_name}{sig}")

# ─────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2: Get our pipeline's tokens (verified correct by test_stepwise)")
print("=" * 70)

from tts_server.tts_model import (
    MegakernelTalker, CODEC_EOS_ID, CODEC_BOS_ID,
    CODEC_PAD_ID, CODEC_NOTHINK_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID,
)
from tts_server.prefill import build_tts_prompt, sequential_prefill, compute_tts_special_embeds
from tts_server.code_predictor import CodePredictor, load_code_predictor_weights

_SPECIAL_SKIP_IDS = {CODEC_PAD_ID, CODEC_NOTHINK_ID, CODEC_BOS_ID,
                     CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID}

talker = MegakernelTalker(verbose=False)
cp_w = load_code_predictor_weights(MODEL_NAME, verbose=False)
predictor = CodePredictor(cp_w, device="cuda")

prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
sequential_prefill(talker, prompt_ids)
tts_pad, _, _ = compute_tts_special_embeds(talker)
prev_hidden = talker._prefill_last_norm_hidden.clone()
embed_dtype = talker._embed_weight.dtype

logits_bos = prev_hidden @ talker._lm_head_weight_f32.T
first_tok = int(logits_bos[:2048].argmax().item())
print(f"  First token: {first_tok}")

prev_tok = first_tok
audio_group0: list[int] = [first_tok]
all_g115: list = []
MAX_TOKENS = 60

for step in range(MAX_TOKENS + 2):
    ph = prev_hidden.unsqueeze(0)
    ge = talker._embed_weight[prev_tok].float().unsqueeze(0)
    g115 = predictor.predict_all_frames(ph, ge, temperature=0.0, top_p=1.0)
    g115_sum = sum(predictor._codec_emb[g][g115[g][0]].float() for g in range(15))
    full_e = talker._embed_weight[prev_tok].float() + g115_sum + tts_pad

    orig = talker._embed_weight[prev_tok].clone()
    talker._embed_weight[prev_tok] = full_e.to(embed_dtype)
    out = talker.step(prev_tok)
    talker._embed_weight[prev_tok] = orig
    prev_hidden = talker._norm_out.clone()

    if out == CODEC_EOS_ID:
        print(f"  EOS at step {step}")
        break
    if out in _SPECIAL_SKIP_IDS or out >= 2048:
        continue

    all_g115.append(g115)
    audio_group0.append(out)
    prev_tok = out

    if len(audio_group0) >= MAX_TOKENS:
        break

print(f"  Got {len(audio_group0)} group0 tokens: {audio_group0[:20]}")

# ─────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3: Decode with official speech_tokenizer")
print("=" * 70)

T = len(audio_group0)
group0_t = torch.tensor(audio_group0, dtype=torch.long)

# Try different code formats
official_pcm = None

# Format A: [1, 16, T] tensor (most likely)
try:
    codes_full = torch.zeros(1, 16, T, dtype=torch.long)
    codes_full[0, 0, :] = group0_t
    if all_g115:
        for g in range(15):
            g_ids = [all_g115[t][g][0] for t in range(T)]
            codes_full[0, g+1, :] = torch.tensor(g_ids, dtype=torch.long)
    with torch.no_grad():
        audio_out = st.decode(codes_full)
    print(f"  Format [1,16,T]: decode() returned type={type(audio_out)}")
    if hasattr(audio_out, 'shape'):
        print(f"    shape={audio_out.shape}")
    official_pcm = audio_out
    print("  SUCCESS with [1, 16, T]")
except Exception as e:
    print(f"  Format [1,16,T] failed: {e}")

if official_pcm is None:
    # Format B: [16, T] (no batch dim)
    try:
        codes_nb = codes_full.squeeze(0)
        with torch.no_grad():
            audio_out = st.decode(codes_nb)
        print(f"  Format [16,T]: decode() returned type={type(audio_out)}, shape={getattr(audio_out,'shape','?')}")
        official_pcm = audio_out
        print("  SUCCESS with [16, T]")
    except Exception as e:
        print(f"  Format [16,T] failed: {e}")

if official_pcm is None:
    # Format C: list of lists
    try:
        codes_list = [audio_group0]
        if all_g115:
            for g in range(15):
                codes_list.append([all_g115[t][g][0] for t in range(T)])
        with torch.no_grad():
            audio_out = st.decode(codes_list)
        print(f"  Format list: decode() returned type={type(audio_out)}")
        official_pcm = audio_out
        print("  SUCCESS with list of lists")
    except Exception as e:
        print(f"  Format list failed: {e}")

# Convert to PCM bytes if needed
if official_pcm is not None:
    import numpy as np
    if isinstance(official_pcm, torch.Tensor):
        audio_f = official_pcm.float().squeeze()
        print(f"  audio tensor shape: {audio_f.shape}, range: [{audio_f.min():.4f}, {audio_f.max():.4f}]")
        peak = audio_f.abs().max().clamp(min=1e-6)
        audio_f = audio_f * (0.9 / peak)
        pcm_bytes = (audio_f.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy().tobytes()
        with open("/workspace/codec_fix_test.wav", "wb") as f:
            f.write(pcm_to_wav(pcm_bytes))
        dur = len(pcm_bytes) / 2 / 24000
        print(f"  Saved /workspace/codec_fix_test.wav ({dur:.2f}s)")
    elif isinstance(official_pcm, np.ndarray):
        audio_f = official_pcm.astype(np.float32).flatten()
        print(f"  audio ndarray shape: {audio_f.shape}, range: [{audio_f.min():.4f}, {audio_f.max():.4f}]")
        peak = np.abs(audio_f).max()
        if peak > 1e-6:
            audio_f = audio_f * (0.9 / peak)
        pcm_bytes = np.clip(audio_f, -1, 1)
        pcm_bytes = (pcm_bytes * 32767).astype(np.int16).tobytes()
        with open("/workspace/codec_fix_test.wav", "wb") as f:
            f.write(pcm_to_wav(pcm_bytes))
        dur = len(pcm_bytes) / 2 / 24000
        print(f"  Saved /workspace/codec_fix_test.wav ({dur:.2f}s)")

# ─────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 4: Diagnose our Qwen3TTSCodec — compare intermediate tensors")
print("=" * 70)

from safetensors.torch import load_file
import os

hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
snap_base = os.path.join(hf_home, "hub",
    f"models--{MODEL_NAME.replace('/', '--')}", "snapshots")
snap = os.path.join(snap_base, sorted(os.listdir(snap_base))[-1])
st_path = os.path.join(snap, "speech_tokenizer", "model.safetensors")
weights = load_file(st_path, device="cuda")

print(f"  All weight keys:")
for k in sorted(weights.keys()):
    print(f"    {k}: {tuple(weights[k].shape)}")

# Check if output_proj has bias
for key in ['decoder.quantizer.rvq_first.output_proj.bias',
            'decoder.quantizer.rvq_rest.output_proj.bias',
            'decoder.pre_transformer.output_proj.bias',
            'decoder.pre_transformer.input_proj.bias']:
    present = key in weights
    print(f"  {key}: {'PRESENT' if present else 'MISSING'}")

print("\nDONE")
