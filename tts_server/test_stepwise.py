"""Step-by-step logit comparison: official HF talker vs our megakernel.

The official model's decode step needs:
  input_ids, past_hidden, tts_pad_embed, trailing_text_hidden, generation_step

Both models share the same prefill (identical inputs_embeds). After prefill,
both use IDENTICAL full_embed at each step (computed via our CP externally)
to verify: do the transformers compute the same hidden state?

Run:
  cd /workspace/qwen_megakernel && /venv/main/bin/python -m tts_server.test_stepwise 2>&1 | tee /workspace/test_stepwise.log
"""
import sys
sys.path.insert(0, '/workspace/qwen_megakernel')

import torch
import torch.nn.functional as F

TEXT = "Hello, how are you today?"
MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
N_STEPS = 8

from tts_server.tts_model import (
    MegakernelTalker, CODEC_BOS_ID, CODEC_EOS_ID, CODEC_PAD_ID,
    CODEC_NOTHINK_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID,
)
from tts_server.prefill import build_tts_prompt, sequential_prefill, compute_tts_special_embeds
from tts_server.code_predictor import CodePredictor, load_code_predictor_weights

SPECIAL = {CODEC_PAD_ID, CODEC_NOTHINK_ID, CODEC_BOS_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID}

print("Loading megakernel talker + CP...")
talker    = MegakernelTalker(verbose=False)
cp_w      = load_code_predictor_weights(MODEL_NAME, verbose=False)
predictor = CodePredictor(cp_w, device="cuda")

print("Loading official HF wrapper...")
from qwen_tts import Qwen3TTSModel
wrapper   = Qwen3TTSModel.from_pretrained(MODEL_NAME)
talker_hf = wrapper.model.talker.cuda().eval()

# ─── Build shared prefill ────────────────────────────────────────────────────
print("Building shared prefill...")
prompt_ids = build_tts_prompt(TEXT, talker.tokenizer)
tts_pad, _, _ = compute_tts_special_embeds(talker)

# Use HF talker's own weights (same as ours, verified by test_logit2)
hf_codec_emb = talker_hf.model.codec_embedding.weight.float().cuda()
hf_text_emb  = talker_hf.model.text_embedding.weight.float().cuda()

def hf_text_proj(x):
    tp    = talker_hf.text_projection
    fc1_w = tp.linear_fc1.weight.float().cuda()
    fc1_b = tp.linear_fc1.bias.float().cuda()
    fc2_w = tp.linear_fc2.weight.float().cuda()
    fc2_b = tp.linear_fc2.bias.float().cuda()
    return F.silu(x @ fc1_w.T + fc1_b) @ fc2_w.T + fc2_b

tts_bos_id, tts_eos_id, tts_pad_id = 151672, 151673, 151671
tts_pad_e_f32 = hf_text_proj(hf_text_emb[[tts_pad_id]])[0]  # [2048]
tts_bos_e_f32 = hf_text_proj(hf_text_emb[[tts_bos_id]])[0]
tts_eos_e_f32 = hf_text_proj(hf_text_emb[[tts_eos_id]])[0]

role_ids = prompt_ids[:3]
text_ids = prompt_ids[3:-5]
M        = len(text_ids)
seq_len  = 3 + 4 + M + 1 + 1

hidden_fp32 = torch.zeros(seq_len, 2048, dtype=torch.float32, device="cuda")
for i, tok in enumerate(role_ids):
    hidden_fp32[i] = hf_text_proj(hf_text_emb[[tok]])[0]
hidden_fp32[3] = tts_pad_e_f32 + hf_codec_emb[CODEC_NOTHINK_ID]
hidden_fp32[4] = tts_pad_e_f32 + hf_codec_emb[CODEC_THINK_BOS_ID]
hidden_fp32[5] = tts_pad_e_f32 + hf_codec_emb[CODEC_THINK_EOS_ID]
hidden_fp32[6] = tts_bos_e_f32 + hf_codec_emb[CODEC_PAD_ID]
text_t = torch.tensor(text_ids, dtype=torch.long, device="cuda")
hidden_fp32[7:7+M] = hf_text_proj(hf_text_emb[text_t]) + hf_codec_emb[CODEC_PAD_ID].unsqueeze(0)
hidden_fp32[7+M]   = tts_eos_e_f32 + hf_codec_emb[CODEC_PAD_ID]
hidden_fp32[8+M]   = tts_pad_e_f32 + hf_codec_emb[CODEC_BOS_ID]

print(f"Prefill shape: {hidden_fp32.shape}  (M={M})")

# ─── HF prefill ──────────────────────────────────────────────────────────────
with torch.no_grad():
    out_hf_pre = talker_hf(
        inputs_embeds=hidden_fp32.unsqueeze(0).to(torch.bfloat16),
        use_cache=True,
    )
kv_hf        = out_hf_pre.past_key_values
past_hid_hf  = out_hf_pre.past_hidden          # [1, 1, 2048] bfloat16
tts_pad_embed_hf = tts_pad_e_f32.unsqueeze(0).unsqueeze(0).to(torch.bfloat16)   # [1,1,2048]
trailing_hf  = tts_pad_embed_hf                                                   # [1,1,2048]
gen_step_hf  = out_hf_pre.generation_step       # should be 0

logits_hf_bos = out_hf_pre.logits[0, -1, :2048].float()
first_tok     = int(logits_hf_bos.argmax().item())
print(f"BOS top token: {first_tok}  gen_step after prefill: {gen_step_hf}")
print(f"past_hidden shape from HF: {past_hid_hf.shape}  dtype: {past_hid_hf.dtype}")

# ─── Megakernel prefill ───────────────────────────────────────────────────────
sequential_prefill(talker, prompt_ids)
prev_h_mk   = talker._prefill_last_norm_hidden.clone()
embed_dtype = talker._embed_weight.dtype

logits_mk_bos = prev_h_mk @ talker._lm_head_weight_f32.T
print(f"MK BOS top token: {int(logits_mk_bos[:2048].argmax())}  "
      f"BOS logit diff: {(logits_hf_bos - logits_mk_bos[:2048]).abs().max():.4f}")

# ─── Step-by-step comparison ─────────────────────────────────────────────────
print("\n" + "=" * 78)
print(f"Step-by-step: {N_STEPS} greedy steps with SAME full_embed")
print("=" * 78)

prev_tok = first_tok

for step in range(N_STEPS):
    # --- Build full_embed via CP (using MK embeddings, same weights) ----------
    ph  = prev_h_mk.unsqueeze(0)
    ge  = talker._embed_weight[prev_tok].float().unsqueeze(0)
    with torch.no_grad():
        g115 = predictor.predict_all_frames(ph, ge, temperature=0.0, top_p=1.0)
    g115_sum   = sum(predictor._codec_emb[g][g115[g][0]].float() for g in range(15))
    full_embed = talker._embed_weight[prev_tok].float() + g115_sum + tts_pad  # [2048]

    # --- Official HF step (pass input_ids + pre-computed full_embed bypassed) -
    # The HF model internally builds full_embed from input_ids + CP.
    # We want to compare: does the HF internal CP produce the same full_embed?
    # Strategy: pass input_ids (HF builds its own full_embed), compare logits.
    input_ids_hf = torch.tensor([[prev_tok]], device="cuda")
    with torch.no_grad():
        out_hf_step = talker_hf(
            input_ids=input_ids_hf,
            past_key_values=kv_hf,
            past_hidden=past_hid_hf,
            trailing_text_hidden=trailing_hf,
            tts_pad_embed=tts_pad_embed_hf,
            generation_step=gen_step_hf,
            use_cache=True,
        )
    kv_hf       = out_hf_step.past_key_values
    past_hid_hf = out_hf_step.past_hidden
    gen_step_hf = out_hf_step.generation_step
    logits_hf   = out_hf_step.logits[0, -1, :2048].float()
    next_tok_hf = int(logits_hf.argmax().item())

    # --- Megakernel step (our embed patching) ---------------------------------
    orig = talker._embed_weight[prev_tok].clone()
    talker._embed_weight[prev_tok] = full_embed.to(embed_dtype)
    _  = talker.step(prev_tok)
    talker._embed_weight[prev_tok] = orig
    prev_h_mk      = talker._norm_out.clone()
    logits_mk      = prev_h_mk @ talker._lm_head_weight_f32.T
    next_tok_mk    = int(logits_mk[:2048].argmax().item())

    diff = (logits_hf - logits_mk[:2048]).abs()
    corr = torch.corrcoef(torch.stack([logits_hf, logits_mk[:2048]]))[0, 1].item()

    status = "MATCH" if next_tok_hf == next_tok_mk else "DIVERGE!"
    print(f"Step {step}: tok={prev_tok:4d} | "
          f"HF→{next_tok_hf:4d}({logits_hf[next_tok_hf]:5.2f}) | "
          f"MK→{next_tok_mk:4d}({logits_mk[next_tok_mk]:5.2f}) | "
          f"corr={corr:.6f} maxdiff={diff.max():.4f} {status}")

    if next_tok_hf == CODEC_EOS_ID:
        print("  → EOS")
        break
    if next_tok_hf in SPECIAL or next_tok_hf >= 2048:
        print(f"  → special/OOV token {next_tok_hf}, using MK token {next_tok_mk}")
        prev_tok = next_tok_mk
        continue

    prev_tok = next_tok_hf

print("\nDONE")
