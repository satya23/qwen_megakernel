"""Phase 0 ground-truth test: run official qwen-tts library and compare with our pipeline.

Run on remote:
  cd /workspace/qwen_megakernel
  nohup /venv/main/bin/python -m tts_server.test_reference > /workspace/test_reference.log 2>&1 &
"""
import sys, os, struct, math, time
sys.path.insert(0, '/workspace/qwen_megakernel')

TEXT = "Hello, how are you today? I hope everything is going well."
MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
HF_HOME = os.environ.get("HF_HOME", "/workspace/.hf_home")

# ── Helpers ────────────────────────────────────────────────────────────────────
def wav_stats(wav_bytes: bytes):
    raw = wav_bytes[44:]
    n = len(raw) // 2
    if n == 0:
        return 0, 0, 0, 0
    samples = struct.unpack(f'<{n}h', raw[:n*2])
    dur = n / 24000
    rms = math.sqrt(sum(s*s for s in samples) / n)
    zcr = sum(1 for i in range(1, n) if samples[i]*samples[i-1] < 0) / n
    max_a = max(abs(s) for s in samples)
    return dur, rms, zcr, max_a

def pcm_to_wav(pcm_bytes: bytes, rate: int = 24000) -> bytes:
    n = len(pcm_bytes) // 2
    hdr = struct.pack('<4sI4s4sIHHIIHH4sI',
        b'RIFF', 36 + len(pcm_bytes), b'WAVE',
        b'fmt ', 16, 1, 1, rate, rate*2, 2, 16,
        b'data', len(pcm_bytes))
    return hdr + pcm_bytes

# ── Official qwen-tts ─────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 0: Official qwen-tts reference")
print("=" * 60)

try:
    import torch
    from qwen_tts import Qwen3TTSModel

    print(f"\nLoading official Qwen3TTSModel from {MODEL_NAME} ...")
    t0 = time.perf_counter()

    # The official model can load from local cache
    model = Qwen3TTSModel.from_pretrained(MODEL_NAME)
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"  Loaded in {load_ms:.0f}ms")

    print(f"\nGenerating: '{TEXT}'")
    t0 = time.perf_counter()
    with torch.no_grad():
        result = model.generate(
            text=[TEXT],
            language="auto",
            speaker=None,
            use_cache=True,
        )
    gen_ms = (time.perf_counter() - t0) * 1000

    # result is a list of numpy arrays or bytes, depending on version
    if isinstance(result, list):
        item = result[0]
        if isinstance(item, bytes):
            pcm = item
        elif hasattr(item, 'tobytes'):
            import numpy as np
            # Convert float32 [-1,1] to int16
            arr = np.array(item)
            if arr.dtype == np.float32:
                arr = (arr * 32767).clip(-32768, 32767).astype(np.int16)
            pcm = arr.tobytes()
        else:
            pcm = bytes(item)
    elif hasattr(result, 'tobytes'):
        pcm = result.tobytes()
    else:
        pcm = bytes(result)

    wav = pcm_to_wav(pcm)
    out_path = "/workspace/official_reference.wav"
    with open(out_path, "wb") as f:
        f.write(wav)

    dur, rms, zcr, max_a = wav_stats(wav)
    print(f"\nOfficial output:")
    print(f"  Duration: {dur:.2f}s")
    print(f"  Gen time: {gen_ms:.0f}ms  RTF={gen_ms/(dur*1000):.2f}")
    print(f"  RMS={rms:.0f}, ZCR={zcr:.4f}, max={max_a}/32767")
    print(f"  Saved → {out_path}")

except Exception as e:
    import traceback
    print(f"\nOfficial model failed: {e}")
    traceback.print_exc()

# ── Our pipeline (v6) ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Our pipeline (current state)")
print("=" * 60)

try:
    import torch
    from tts_server.tts_model import MegakernelTalker, CODEC_BOS_ID, CODEC_EOS_ID, MODEL_NAME
    from tts_server.codec import Qwen3TTSCodec, SAMPLES_PER_TOKEN, SAMPLE_RATE
    from tts_server.code_predictor import CodePredictor, load_code_predictor_weights
    from tts_server.prefill import build_tts_prompt, sequential_prefill
    from tts_server.talker_decoder import _SPECIAL_SKIP_IDS

    print("\nLoading components...")
    codec = Qwen3TTSCodec.from_pretrained()
    talker = MegakernelTalker(verbose=False)
    cp_w = load_code_predictor_weights(MODEL_NAME, verbose=False)
    predictor = CodePredictor(cp_w, device="cuda")

    MAX_FRAMES = 100
    AUDIO_FPS = SAMPLE_RATE / SAMPLES_PER_TOKEN  # 9.375

    prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
    t0 = time.perf_counter()
    sequential_prefill(talker, prompt_ids)
    prefill_ms = (time.perf_counter() - t0) * 1000
    print(f"  Prefill: {prefill_ms:.0f}ms  pos={talker._position}")

    tok = CODEC_BOS_ID
    group0_tokens = []
    talker_hiddens = []
    group0_embeds = []
    t0 = time.perf_counter()

    for step in range(MAX_FRAMES + 50):
        tok = talker.step_with_sampling(tok, temperature=0.9, top_p=0.95)
        if tok == CODEC_EOS_ID:
            print(f"  EOS at step {step}")
            break
        if tok in _SPECIAL_SKIP_IDS or tok >= 2048:
            continue
        group0_tokens.append(tok)
        talker_hiddens.append(talker._norm_out.clone())
        group0_embeds.append(talker._embed_weight[tok].float())
        if len(group0_tokens) >= MAX_FRAMES:
            break

    decode_ms = (time.perf_counter() - t0) * 1000
    n = len(group0_tokens)
    print(f"  {n} tokens in {decode_ms:.0f}ms  ({n/decode_ms*1000:.1f} tok/s)")

    if n == 0:
        print("  ERROR: 0 audio tokens generated")
    else:
        ph = torch.stack(talker_hiddens, dim=0)
        ge = torch.stack(group0_embeds, dim=0)
        all_groups = predictor.predict_all_frames(ph, ge, temperature=0.8, top_p=0.8)
        pcm = codec.decode_batch_with_groups(group0_tokens, all_groups)
        wav = pcm_to_wav(pcm)

        out_path = "/workspace/our_pipeline.wav"
        with open(out_path, "wb") as f:
            f.write(wav)

        dur, rms, zcr, max_a = wav_stats(wav)
        total_ms = prefill_ms + decode_ms
        print(f"\nOur output:")
        print(f"  Duration: {dur:.2f}s")
        print(f"  Total time: {total_ms:.0f}ms  RTF={total_ms/(dur*1000):.2f}")
        print(f"  RMS={rms:.0f}, ZCR={zcr:.4f}, max={max_a}/32767")
        print(f"  Saved → {out_path}")

        # Token analysis
        print(f"\n  group-0 tokens (first 20): {group0_tokens[:20]}")
        print(f"  unique group-0: {len(set(group0_tokens))}/{n}")

except Exception as e:
    import traceback
    print(f"\nOur pipeline failed: {e}")
    traceback.print_exc()

print("\n" + "=" * 60)
print("DONE — download both WAVs and listen to compare")
print("  /workspace/official_reference.wav")
print("  /workspace/our_pipeline.wav")
print("=" * 60)
