"""Diagnose EOS generation: track logit for EOS token at each decode step.

Run: nohup /venv/main/bin/python -m tts_server.test_eos_diagnostic > /workspace/test_eos.log 2>&1 &
"""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
from tts_server.tts_model import (
    MegakernelTalker,
    CODEC_NOTHINK_ID, CODEC_EOS_ID,
    MODEL_NAME,
)
from tts_server.codec import Qwen3TTSCodec, SAMPLES_PER_TOKEN, SAMPLE_RATE
from tts_server.code_predictor import CodePredictor, load_code_predictor_weights
from tts_server.prefill import build_tts_prompt, sequential_prefill
from tts_server.talker_decoder import _SPECIAL_SKIP_IDS, TalkerStream

AUDIO_FPS = SAMPLE_RATE / SAMPLES_PER_TOKEN  # 9.375 Hz

print("Loading models...")
codec = Qwen3TTSCodec.from_pretrained()
talker = MegakernelTalker(verbose=True)
cp_w = load_code_predictor_weights(MODEL_NAME)
predictor = CodePredictor(cp_w, device="cuda")

TEXTS = [
    ("short", "Hello, how are you?"),
    ("medium", "The quick brown fox jumps over the lazy dog."),
    ("long", "One two three four five six seven eight nine ten."),
]

for label, TEXT in TEXTS:
    print(f"\n{'='*60}")
    print(f"Text ({label}): '{TEXT}'")
    words = len(TEXT.split())
    est_frames = int(words / 2.5 * AUDIO_FPS) + 20
    print(f"  Est. speech frames: {est_frames} ({words} words @ 2.5 wps, {AUDIO_FPS:.2f} fps)")

    prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
    talker.reset()
    sequential_prefill(talker, prompt_ids)

    # Run generation and track EOS logit at each step
    # NOTHINK seed: model naturally generates startup tokens (2076→BOS) then audio
    tok = CODEC_NOTHINK_ID   # seed: model enters nothink mode, produces startup then audio
    audio_tokens = []
    talker_hiddens = []
    group0_embeds = []

    print(f"\n  Step | Token | EOS-prob | Top-5 tokens")
    print(f"  -----|-------|----------|-------------")

    for step in range(min(80, est_frames + 30)):
        tok = talker.step_with_sampling(tok, temperature=0.9, top_p=0.95)

        # Get full logits for diagnostics
        logits = talker.get_logits()  # [3072]
        probs = torch.softmax(logits, dim=-1)
        eos_prob = probs[CODEC_EOS_ID].item()
        top5 = probs.topk(5)
        top5_str = " ".join(f"{i.item()}({p.item():.3f})" for i, p in zip(top5.indices, top5.values))

        if tok == CODEC_EOS_ID:
            print(f"  {step+1:4d} | EOS!  | {eos_prob:.4f}   | {top5_str}")
            break

        if tok in _SPECIAL_SKIP_IDS or tok >= 2048:
            print(f"  {step+1:4d} | SPL{tok} | {eos_prob:.4f}   | {top5_str}")
            continue

        audio_tokens.append(tok)
        talker_hiddens.append(talker._norm_out.clone())
        group0_embeds.append(talker._embed_weight[tok].float())
        print(f"  {step+1:4d} | {tok:5d} | {eos_prob:.4f}   | {top5_str}")

    n = len(audio_tokens)
    print(f"\n  Collected {n} audio frames, unique: {len(set(audio_tokens))}")
    print(f"  Top tokens: {sorted([(audio_tokens.count(t), t) for t in set(audio_tokens)], reverse=True)[:5]}")

    if n == 0:
        print("  No audio frames!")
        continue

    # Decode first N frames (expected speech duration) and all N frames
    N_speech = min(n, est_frames)

    # Code predictor for groups 1-15
    ph = torch.stack(talker_hiddens, dim=0)
    ge = torch.stack(group0_embeds, dim=0)
    all_groups = predictor.predict_all_frames(ph, ge, temperature=0.8, top_p=0.8)

    # Full audio
    pcm_full = codec.decode_batch_with_groups(audio_tokens, all_groups)
    wav_full = TalkerStream.pcm_to_wav(pcm_full)
    path_full = f"/workspace/test_eos_{label}_all.wav"
    with open(path_full, "wb") as f:
        f.write(wav_full)
    arr = torch.frombuffer(bytearray(pcm_full), dtype=torch.int16)
    dur_full = n / AUDIO_FPS
    print(f"\n  Full ({n} frames, {dur_full:.1f}s): max={arr.abs().max().item()}/32767  → {path_full}")

    # Speech-only (estimated duration)
    groups_speech = [g[:N_speech] for g in all_groups]
    pcm_speech = codec.decode_batch_with_groups(audio_tokens[:N_speech], groups_speech)
    wav_speech = TalkerStream.pcm_to_wav(pcm_speech)
    path_speech = f"/workspace/test_eos_{label}_speech.wav"
    with open(path_speech, "wb") as f:
        f.write(wav_speech)
    arr_s = torch.frombuffer(bytearray(pcm_speech), dtype=torch.int16)
    dur_s = N_speech / AUDIO_FPS
    print(f"  Speech ({N_speech} frames, {dur_s:.1f}s): max={arr_s.abs().max().item()}/32767  → {path_speech}")

print("\nDONE")
