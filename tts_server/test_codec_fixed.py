"""Quick test: fixed codec produces speech audio.

Run:
  cd /workspace/qwen_megakernel && /venv/main/bin/python -m tts_server.test_codec_fixed 2>&1 | tee /workspace/test_codec_fixed.log
"""
import sys, struct, math
sys.path.insert(0, '/workspace/qwen_megakernel')
import torch

TEXT = "Hello, how are you today?"
MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

def pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    n = len(pcm) // 2
    hdr = struct.pack('<4sI4s4sIHHIIHH4sI',
        b'RIFF', 36 + len(pcm), b'WAVE', b'fmt ', 16, 1, 1, rate, rate*2, 2, 16, b'data', len(pcm))
    return hdr + pcm

def wav_stats(pcm: bytes):
    n = len(pcm) // 2
    if n == 0: return 0, 0, 0, 0
    samples = struct.unpack(f'<{n}h', pcm[:n*2])
    dur = n / 24000
    rms = math.sqrt(sum(s*s for s in samples) / n)
    zcr = sum(1 for i in range(1,n) if samples[i]*samples[i-1] < 0) / n
    return dur, rms, zcr, max(abs(s) for s in samples)

from tts_server.tts_model import (MegakernelTalker, CODEC_EOS_ID, CODEC_BOS_ID,
    CODEC_PAD_ID, CODEC_NOTHINK_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID)
from tts_server.prefill import build_tts_prompt, sequential_prefill, compute_tts_special_embeds
from tts_server.code_predictor import CodePredictor, load_code_predictor_weights
from tts_server.codec import Qwen3TTSCodec

_SKIP = {CODEC_PAD_ID, CODEC_NOTHINK_ID, CODEC_BOS_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID}

print("Loading models...")
talker = MegakernelTalker(verbose=False)
cp_w = load_code_predictor_weights(MODEL_NAME, verbose=False)
predictor = CodePredictor(cp_w, device="cuda")
codec = Qwen3TTSCodec.from_pretrained(MODEL_NAME)

print("Prefill...")
prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
sequential_prefill(talker, prompt_ids)
tts_pad, _, _ = compute_tts_special_embeds(talker)
prev_hidden = talker._prefill_last_norm_hidden.clone()
embed_dtype = talker._embed_weight.dtype

logits = prev_hidden @ talker._lm_head_weight_f32.T
first_tok = int(logits[:2048].argmax().item())
print(f"First tok: {first_tok}")

prev_tok = first_tok
group0 = [first_tok]
all_g115 = []

print("Decoding tokens...")
for step in range(100):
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
        print(f"EOS at step {step}")
        break
    if out in _SKIP or out >= 2048:
        continue

    all_g115.append(g115)
    group0.append(out)
    prev_tok = out

print(f"Generated {len(group0)} tokens: {group0[:20]}")

T = len(group0)
if all_g115 and len(all_g115) == T:
    rest = [[all_g115[t][g][0] for t in range(T)] for g in range(15)]
elif all_g115:
    T2 = min(T, len(all_g115))
    rest = [[all_g115[t][g][0] for t in range(T2)] for g in range(15)]
    group0 = group0[:T2]
    T = T2
    print(f"Note: using {T} tokens (g115 length mismatch)")
else:
    rest = None

print("Decoding audio...")
if rest:
    pcm = codec.decode_batch_with_groups(group0, rest)
else:
    pcm = codec.decode_batch(group0)

dur, rms, zcr, peak = wav_stats(pcm)
print(f"Audio stats: dur={dur:.2f}s  rms={rms:.0f}  zcr={zcr:.4f}  peak={peak}")
print(f"Expected speech: zcr 0.05-0.15, rms 1000-8000")
print(f"Expected noise:  zcr 0.3-0.5,  rms 5000-15000")

wav = pcm_to_wav(pcm)
with open("/workspace/codec_fixed.wav", "wb") as f:
    f.write(wav)
print("Saved: /workspace/codec_fixed.wav")
print("DONE")
