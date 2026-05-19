"""Definitive root-cause test: compare official decode vs our decode token-by-token.

Tests:
  1. Embed patch effectiveness — does the kernel actually see the patched embed?
  2. Greedy decode comparison — do our group0 tokens match the official model?
  3. Audio comparison — do the final WAVs have similar statistics?

Run:
  cd /workspace && /venv/main/bin/python -m tts_server.test_decode_compare 2>&1 | tee /workspace/test_decode_compare.log
"""
import sys, os, struct, math, time
sys.path.insert(0, '/workspace/qwen_megakernel')

import torch

TEXT = "Hello, how are you today?"
MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MAX_TOKENS = 40

def pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    n = len(pcm) // 2
    hdr = struct.pack('<4sI4s4sIHHIIHH4sI',
        b'RIFF', 36 + len(pcm), b'WAVE',
        b'fmt ', 16, 1, 1, rate, rate*2, 2, 16, b'data', len(pcm))
    return hdr + pcm

def wav_stats(pcm: bytes):
    n = len(pcm) // 2
    if n == 0:
        return 0, 0, 0, 0
    samples = struct.unpack(f'<{n}h', pcm[:n*2])
    dur = n / 24000
    rms = math.sqrt(sum(s*s for s in samples) / n)
    zcr = sum(1 for i in range(1,n) if samples[i]*samples[i-1] < 0) / n
    return dur, rms, zcr, max(abs(s) for s in samples)

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("TEST 1: Embed patch effectiveness")
print("=" * 70)

try:
    from tts_server.tts_model import MegakernelTalker
    from tts_server.prefill import build_tts_prompt, sequential_prefill, compute_tts_special_embeds

    talker = MegakernelTalker(verbose=False)
    tokenizer = talker.tokenizer
    prompt_ids = build_tts_prompt(TEXT, tokenizer)

    sequential_prefill(talker, prompt_ids)
    tts_pad, _, _ = compute_tts_special_embeds(talker)
    prev_hidden = talker._prefill_last_norm_hidden.clone()

    logits_bos = prev_hidden @ talker._lm_head_weight_f32.T
    first_tok = int(logits_bos[:2048].argmax().item())
    print(f"  First audio token (greedy): {first_tok}")
    print(f"  Embed dtype: {talker._embed_weight.dtype}")

    # Run step WITHOUT patch (original embed only)
    sequential_prefill(talker, prompt_ids)
    out_nopatch = talker.step(first_tok)
    logits_nopatch = talker._norm_out.clone() @ talker._lm_head_weight_f32.T
    top_nopatch = int(logits_nopatch[:2048].argmax().item())

    # Run step WITH tts_pad patch (no CP groups, just tts_pad)
    sequential_prefill(talker, prompt_ids)
    orig = talker._embed_weight[first_tok].clone()
    full_e = talker._embed_weight[first_tok].float() + tts_pad
    talker._embed_weight[first_tok] = full_e.to(talker._embed_weight.dtype)
    out_patched = talker.step(first_tok)
    talker._embed_weight[first_tok] = orig
    logits_patched = talker._norm_out.clone() @ talker._lm_head_weight_f32.T
    top_patched = int(logits_patched[:2048].argmax().item())

    diff = (logits_nopatch[:2048] - logits_patched[:2048]).abs()
    print(f"\n  Without patch: top next token = {top_nopatch}")
    print(f"  With tts_pad patch: top next token = {top_patched}")
    print(f"  Logit max abs diff: {diff.max().item():.4f}")
    print(f"  Logit mean abs diff: {diff.mean().item():.4f}")

    if diff.max().item() < 0.01:
        print("  *** FAIL: embed patch has NO effect — kernel ignores patch! ***")
    elif diff.max().item() > 0.5:
        print("  *** PASS: embed patch IS effective ***")
    else:
        print("  *** BORDERLINE: small diff — possible partial effect ***")

except Exception as e:
    import traceback
    print(f"  ERROR: {e}")
    traceback.print_exc()

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("TEST 2: Official model greedy decode — capture group0 tokens")
print("=" * 70)

official_group0 = []
official_pcm = None

try:
    from qwen_tts import Qwen3TTSModel
    import torch.nn.functional as F

    wrapper = Qwen3TTSModel.from_pretrained(MODEL_NAME)
    inner   = wrapper.model       # Qwen3TTSForConditionalGeneration
    talker_hf = inner.talker      # Qwen3TTSTalkerForConditionalGeneration
    talker_hf.eval()

    from tts_server.prefill import (
        build_tts_prompt, compute_tts_special_embeds,
        _text_proj_tok, _text_proj,
    )
    from tts_server.tts_model import (
        CODEC_BOS_ID, CODEC_EOS_ID, CODEC_PAD_ID,
        CODEC_NOTHINK_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID,
    )

    # Build prefill embeds using official HF model's own weights
    proc = wrapper.processor
    text_ids_hf = proc.tokenizer.encode(TEXT, add_special_tokens=False)

    # Get the official talker's embedding tables
    hf_codec_emb = talker_hf.model.codec_embedding.weight.float()  # [3072, 2048]
    hf_text_emb  = talker_hf.model.text_embedding.weight.float()   # [151936, 2048]

    def hf_text_proj(x):
        fc1_w = talker_hf.model.text_projection.linear_fc1.weight.float()
        fc1_b = talker_hf.model.text_projection.linear_fc1.bias.float()
        fc2_w = talker_hf.model.text_projection.linear_fc2.weight.float()
        fc2_b = talker_hf.model.text_projection.linear_fc2.bias.float()
        mid = F.silu(x @ fc1_w.T + fc1_b)
        return mid @ fc2_w.T + fc2_b

    tts_bos_id  = 151672
    tts_eos_id  = 151673
    tts_pad_id  = 151671

    tts_pad_e = hf_text_proj(hf_text_emb[tts_pad_id].unsqueeze(0)).squeeze(0)
    tts_bos_e = hf_text_proj(hf_text_emb[tts_bos_id].unsqueeze(0)).squeeze(0)
    tts_eos_e = hf_text_proj(hf_text_emb[tts_eos_id].unsqueeze(0)).squeeze(0)

    assistant_toks = proc.tokenizer.encode(
        f"<|im_start|>assistant\n{TEXT}<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False
    )
    role_ids = assistant_toks[:3]
    text_ids_prompt = assistant_toks[3:-5]
    M = len(text_ids_prompt)

    seq_len = 3 + 4 + M + 1 + 1
    hidden = torch.zeros(seq_len, 2048, dtype=torch.float32, device="cuda")

    for i, tok in enumerate(role_ids):
        hidden[i] = hf_text_proj(hf_text_emb[tok].unsqueeze(0).cuda()).squeeze(0)

    hidden[3] = tts_pad_e.cuda() + hf_codec_emb[CODEC_NOTHINK_ID].cuda()
    hidden[4] = tts_pad_e.cuda() + hf_codec_emb[CODEC_THINK_BOS_ID].cuda()
    hidden[5] = tts_pad_e.cuda() + hf_codec_emb[CODEC_THINK_EOS_ID].cuda()
    hidden[6] = tts_bos_e.cuda() + hf_codec_emb[CODEC_PAD_ID].cuda()

    text_t = torch.tensor(text_ids_prompt, dtype=torch.long, device="cuda")
    hidden[7:7+M] = (
        hf_text_proj(hf_text_emb[text_t].float().cuda()) +
        hf_codec_emb[CODEC_PAD_ID].cuda().unsqueeze(0)
    )
    hidden[7+M] = tts_eos_e.cuda() + hf_codec_emb[CODEC_PAD_ID].cuda()
    hidden[8+M] = tts_pad_e.cuda() + hf_codec_emb[CODEC_BOS_ID].cuda()

    with torch.no_grad():
        out = talker_hf(
            inputs_embeds=hidden.unsqueeze(0).to(torch.bfloat16).cuda(),
            use_cache=True,
        )
    logits_hf_bos = out.logits[0, -1, :2048].float()
    first_tok_hf = int(logits_hf_bos.argmax().item())
    print(f"  Official first token (greedy): {first_tok_hf}")

    # Now do greedy decode for MAX_TOKENS steps
    kv = out.past_key_values
    cur_tok = first_tok_hf
    official_group0 = [first_tok_hf]
    SPECIAL = {CODEC_PAD_ID, CODEC_NOTHINK_ID, CODEC_BOS_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID, 2154, 2155}

    for step in range(MAX_TOKENS - 1):
        cur_embed = hf_codec_emb[cur_tok].unsqueeze(0).unsqueeze(0).to(torch.bfloat16).cuda()
        # Add tts_pad (this is just group0 embed + tts_pad, no CP for simplicity)
        step_in = (hf_codec_emb[cur_tok].float() + tts_pad_e).to(torch.bfloat16).unsqueeze(0).unsqueeze(0).cuda()
        with torch.no_grad():
            out2 = talker_hf(
                inputs_embeds=step_in,
                past_key_values=kv,
                use_cache=True,
            )
        kv = out2.past_key_values
        logits_step = out2.logits[0, -1, :2048].float()
        cur_tok = int(logits_step.argmax().item())
        if cur_tok == CODEC_EOS_ID:
            print(f"  Official EOS at step {step+1}")
            break
        if cur_tok in SPECIAL or cur_tok >= 2048:
            continue
        official_group0.append(cur_tok)

    print(f"  Official group0 tokens ({len(official_group0)}): {official_group0[:20]}")

except Exception as e:
    import traceback
    print(f"  ERROR: {e}")
    traceback.print_exc()

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("TEST 3: Our pipeline greedy decode — capture group0 tokens")
print("=" * 70)

our_group0 = []

try:
    from tts_server.tts_model import MegakernelTalker, CODEC_EOS_ID, CODEC_BOS_ID
    from tts_server.prefill import build_tts_prompt, sequential_prefill, compute_tts_special_embeds
    from tts_server.talker_decoder import _SPECIAL_SKIP_IDS
    from tts_server.code_predictor import CodePredictor, load_code_predictor_weights

    talker = MegakernelTalker(verbose=False)
    cp_w = load_code_predictor_weights(MODEL_NAME, verbose=False)
    predictor = CodePredictor(cp_w, device="cuda")

    prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
    sequential_prefill(talker, prompt_ids)
    tts_pad, _, _ = compute_tts_special_embeds(talker)
    prev_hidden = talker._prefill_last_norm_hidden.clone()

    logits_bos = prev_hidden @ talker._lm_head_weight_f32.T
    first_tok = int(logits_bos[:2048].argmax().item())
    print(f"  Our first token (greedy): {first_tok}")

    if first_tok in _SPECIAL_SKIP_IDS or first_tok >= 2048:
        prev_tok = CODEC_BOS_ID
        pending = None
    else:
        prev_tok = first_tok
        pending  = first_tok

    our_group0 = [first_tok] if pending is not None else []
    embed_dtype = talker._embed_weight.dtype

    for step in range(MAX_TOKENS + 2):
        # CP step
        ph  = prev_hidden.unsqueeze(0)
        ge  = talker._embed_weight[prev_tok].float().unsqueeze(0)
        g115 = predictor.predict_all_frames(ph, ge, temperature=0.0, top_p=1.0)
        g115_sum = sum(
            predictor._codec_emb[g][g115[g][0]].float()
            for g in range(15)
        )
        full_e = talker._embed_weight[prev_tok].float() + g115_sum + tts_pad

        if pending is not None:
            if len(our_group0) < len([pending]) + len(our_group0):
                pass  # already added first_tok
            pending = None

        # Patch, step, restore
        orig = talker._embed_weight[prev_tok].clone()
        talker._embed_weight[prev_tok] = full_e.to(embed_dtype)
        out = talker.step(prev_tok)  # greedy (kernel argmax)
        talker._embed_weight[prev_tok] = orig
        prev_hidden = talker._norm_out.clone()

        if out == CODEC_EOS_ID:
            print(f"  Our EOS at step {step}")
            break
        if out in _SPECIAL_SKIP_IDS or out >= 2048:
            continue

        our_group0.append(out)
        prev_tok = out

        if len(our_group0) >= MAX_TOKENS:
            break

    print(f"  Our group0 tokens ({len(our_group0)}): {our_group0[:20]}")

    if official_group0 and our_group0:
        match = sum(a == b for a, b in zip(official_group0, our_group0))
        n = min(len(official_group0), len(our_group0))
        print(f"\n  Token match: {match}/{n} ({100*match/n:.1f}%)")
        print(f"  Official: {official_group0[:20]}")
        print(f"  Ours:     {our_group0[:20]}")

except Exception as e:
    import traceback
    print(f"  ERROR: {e}")
    traceback.print_exc()

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("TEST 4: Decode our tokens + official tokens through codec")
print("=" * 70)

try:
    from tts_server.codec import Qwen3TTSCodec
    from tts_server.tts_model import MegakernelTalker
    from tts_server.code_predictor import CodePredictor, load_code_predictor_weights
    from tts_server.prefill import build_tts_prompt, sequential_prefill, compute_tts_special_embeds
    from tts_server.talker_decoder import _SPECIAL_SKIP_IDS

    codec = Qwen3TTSCodec.from_pretrained()

    if our_group0:
        pcm_ours = codec.decode_batch(our_group0)
        with open("/workspace/ours_greedy.wav", "wb") as f:
            f.write(pcm_to_wav(pcm_ours))
        dur, rms, zcr, mx = wav_stats(pcm_ours)
        print(f"  OUR audio: dur={dur:.2f}s rms={rms:.0f} zcr={zcr:.4f} max={mx}")
        print(f"  Saved → /workspace/ours_greedy.wav")

    if official_group0:
        pcm_off = codec.decode_batch(official_group0)
        with open("/workspace/official_greedy.wav", "wb") as f:
            f.write(pcm_to_wav(pcm_off))
        dur, rms, zcr, mx = wav_stats(pcm_off)
        print(f"  OFFICIAL audio: dur={dur:.2f}s rms={rms:.0f} zcr={zcr:.4f} max={mx}")
        print(f"  Saved → /workspace/official_greedy.wav")

except Exception as e:
    import traceback
    print(f"  ERROR: {e}")
    traceback.print_exc()

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
