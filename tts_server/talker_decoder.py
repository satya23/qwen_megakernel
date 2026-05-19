"""Streaming talker decoder: text prompt → PCM audio bytes, frame by frame.

Decode flow (matches official non-streaming Qwen3TTS inference):
  1. Build TTS prompt (official assistant format)
  2. Dual-stream prefill: text + codec preamble → KV cache
  3. Bake tts_pad_embed into codec embed table for each decode step
  4. Seed decode with CODEC_BOS_ID (the "last prefill position" equivalent)
  5. Loop: megakernel step() → collect audio tokens
  6. Batch decode codec (all 16 RVQ groups via CodePredictor) → yield PCM

Why tts_pad_embed baking:
  In the official model, each decode step input = sum(16 codec embeds) + tts_pad_embed.
  In non-streaming mode, tts_pad_embed is a constant added at every step.
  We replicate this by temporarily adding tts_pad_embed to the entire codec
  embedding table for the duration of the decode loop, then restoring it.
  The original table is saved separately for use by the CodePredictor.
"""

from __future__ import annotations
from typing import Iterator, List, Optional, TYPE_CHECKING
import time
import torch

if TYPE_CHECKING:
    from tts_server.tts_model import MegakernelTalker
    from tts_server.codec import Qwen3TTSCodec

from tts_server.tts_model import (
    CODEC_EOS_ID,
    CODEC_BOS_ID,
    CODEC_PAD_ID,
    CODEC_NOTHINK_ID,
    CODEC_THINK_ID,
    CODEC_THINK_BOS_ID,
    CODEC_THINK_EOS_ID,
    TTS_BOS_TOKEN_ID,
    AUDIO_TOKENS_PER_SEC,
)

# Non-audio special tokens within the talker vocab — skip these during decode.
# pad=2148, bos=2149, eos=2150, think=2154, nothink=2155, think_bos=2156, think_eos=2157
_SPECIAL_SKIP_IDS = {
    CODEC_PAD_ID, CODEC_NOTHINK_ID, CODEC_BOS_ID,
    CODEC_THINK_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID,
}

MAX_AUDIO_TOKENS = 2000   # safety cap (~154 seconds at 13 Hz)


class TalkerStream:
    """Orchestrates megakernel talker decode and codec streaming."""

    def __init__(
        self,
        talker: "MegakernelTalker",
        codec:  "Qwen3TTSCodec",
        text_backbone=None,
        voice_description: str = "",
        code_predictor=None,
    ):
        self.talker            = talker
        self.codec             = codec
        self.text_backbone     = text_backbone
        self.voice_description = voice_description
        self.code_predictor    = code_predictor

        self.last_ttfc_ms:   Optional[float] = None
        self.last_rtf:       Optional[float] = None
        self.last_tok_per_s: Optional[float] = None

    def generate(
        self,
        text: str,
        max_audio_tokens: int = MAX_AUDIO_TOKENS,
        temperature: float = 0.9,
        top_p: float = 0.95,
        chunk_tokens: int = 0,
    ) -> Iterator[bytes]:
        """Stream PCM audio bytes for the given text input.

        Decode loop matches the official Qwen3-TTS non-streaming inference:
          At each step t, CodePredictor runs with (hidden_{t-1}, embed(group0_{t-1}))
          to get groups_1-15 for frame t-1.  The talker then sees the full
          sum(16 codec embeds) + tts_pad as its input, producing group0_t.

        chunk_tokens=0 (default): batch mode — collect all tokens, decode once.
        chunk_tokens>0: streaming — yield PCM after every N audio frames.
        """
        from tts_server.prefill import (
            build_tts_prompt, batched_prefill, sequential_prefill,
            compute_tts_special_embeds,
        )

        # ---- Step 1: build prompt -------------------------------------------
        prompt_ids = build_tts_prompt(
            text, self.talker.tokenizer, self.voice_description
        )

        # ---- Step 2: dual-stream prefill ------------------------------------
        t_start = time.perf_counter()

        if self.text_backbone is not None:
            batched_prefill(self.text_backbone, self.talker, prompt_ids)
        else:
            sequential_prefill(self.talker, prompt_ids)

        t_prefill_done = time.perf_counter()

        # ---- Step 3: tts_pad embed (constant for all decode steps) ---------
        tts_pad, _, _ = compute_tts_special_embeds(self.talker)  # [HIDDEN_SIZE] float32

        # ---- Step 4: sample first audio token from prefill logits -------------
        # BOS was the last prefill position. Its normed hidden gives logits for
        # group0[0].  We sample here rather than running step(BOS) so that BOS
        # is processed with its correct simple embed (tts_pad + codec_BOS) during
        # the prefill, matching the official non-streaming decode exactly.

        prev_hidden = getattr(self.talker, '_prefill_last_norm_hidden', None)
        if prev_hidden is None:
            prev_hidden = torch.zeros(2048, dtype=torch.float32, device='cuda')

        _logits = prev_hidden @ self.talker._lm_head_weight_f32.T  # [VOCAB_SIZE]
        if temperature == 0.0:
            _first_tok = int(_logits.argmax().item())
        else:
            _p = torch.softmax(_logits / temperature, dim=-1)
            if top_p < 1.0:
                _sp, _si = torch.sort(_p, descending=True)
                _cum = torch.cumsum(_sp, dim=-1)
                _sp  = _sp.masked_fill((_cum - _sp) > top_p, 0.0)
                _sp  = _sp / _sp.sum().clamp(min=1e-8)
                _first_tok = int(_si[torch.multinomial(_sp, 1)].item())
            else:
                _first_tok = int(torch.multinomial(_p, 1).item())

        if _first_tok == CODEC_EOS_ID:
            return   # prefill immediately predicted EOS → nothing to generate

        # ---- Step 5: in-loop CodePredictor decode ---------------------------
        # Official flow at step t:
        #   1. CP(hidden_{t-1}, embed(group0_{t-1})) → groups_1-15 for frame t-1
        #   2. full_embed = embed(group0_{t-1}) + sum(g1-15 embeds) + tts_pad
        #   3. talker(full_embed) → group0_t
        #
        # We implement this via embed-table row patching (no kernel change needed):
        #   save orig = embed_weight[prev_tok]
        #   embed_weight[prev_tok] = full_embed
        #   run step(prev_tok) → out
        #   restore embed_weight[prev_tok] = orig
        #
        # pending_tok: the last valid audio token whose g115 hasn't been recorded
        # yet.  At each step, CP runs for prev_tok, then we record pending_tok
        # (= prev_tok) with that g115 before running the talker.

        # Initialise with the first audio token from the prefill
        if _first_tok in _SPECIAL_SKIP_IDS or _first_tok >= 2048:
            prev_tok    = CODEC_BOS_ID  # fallback if prefill returned something odd
            pending_tok: Optional[int] = None
        else:
            prev_tok    = _first_tok
            pending_tok = _first_tok    # will be recorded at step 0 with its g115

        n_consecutive_special = 0
        total_audio_tokens    = 0
        first_chunk           = True
        t_decode_start        = t_prefill_done
        embed_dtype           = self.talker._embed_weight.dtype

        # Batch-mode accumulators
        audio_token_ids:  List[int] = []
        frame_groups_list: list     = []   # list of g115 per recorded frame

        # Streaming-mode accumulators
        chunk_ids:         List[int] = []
        chunk_groups_list: list      = []

        def _decode_chunk(ids: List[int], grps: list) -> Optional[bytes]:
            if not ids:
                return None
            if self.code_predictor is not None and grps:
                groups_1_15 = [
                    [grps[t][g][0] for t in range(len(ids))]
                    for g in range(15)
                ]
                return self.codec.decode_batch_with_groups(ids, groups_1_15)
            return self.codec.decode_batch(ids)

        for _step in range(max_audio_tokens + 2):
            # A. Run CodePredictor for prev_tok → g115 for prev_tok's frame
            if self.code_predictor is not None:
                ph  = prev_hidden.unsqueeze(0)                                  # [1, 2048]
                ge  = self.talker._embed_weight[prev_tok].float().unsqueeze(0)  # [1, 2048]
                g115 = self.code_predictor.predict_all_frames(
                    ph, ge, temperature=0.8, top_p=0.8
                )
                g115_sum = sum(
                    self.code_predictor._codec_emb[g][g115[g][0]].float()
                    for g in range(15)
                )
                full_embed = (
                    self.talker._embed_weight[prev_tok].float() + g115_sum + tts_pad
                )
            else:
                g115       = None
                full_embed = self.talker._embed_weight[prev_tok].float() + tts_pad

            # B. Record pending_tok (= prev_tok from last valid step) with its g115.
            #    This happens one step after the token was generated, because we
            #    need this step's CP output (g115) to complete the frame.
            if pending_tok is not None:
                if chunk_tokens > 0:
                    chunk_ids.append(pending_tok)
                    if g115 is not None:
                        chunk_groups_list.append(g115)
                    if len(chunk_ids) >= chunk_tokens:
                        pcm = _decode_chunk(chunk_ids, chunk_groups_list)
                        if pcm:
                            if first_chunk:
                                self.last_ttfc_ms = (time.perf_counter() - t_start) * 1000
                                first_chunk = False
                            yield pcm
                        chunk_ids         = []
                        chunk_groups_list = []
                else:
                    audio_token_ids.append(pending_tok)
                    if g115 is not None:
                        frame_groups_list.append(g115)

                total_audio_tokens += 1
                pending_tok = None

                if total_audio_tokens >= max_audio_tokens:
                    break

            # C. Patch embed table, run talker step, restore
            orig_embed = self.talker._embed_weight[prev_tok].clone()
            self.talker._embed_weight[prev_tok] = full_embed.to(embed_dtype)

            if temperature == 0.0:
                out = self.talker.step(prev_tok)
            else:
                out = self.talker.step_with_sampling(
                    prev_tok, temperature=temperature, top_p=top_p
                )

            self.talker._embed_weight[prev_tok] = orig_embed
            prev_hidden = self.talker._norm_out.clone()

            # D. Handle output token
            if out == CODEC_EOS_ID:
                break

            if out in _SPECIAL_SKIP_IDS or out >= 2048:
                n_consecutive_special += 1
                if n_consecutive_special >= 8:
                    break
                # Do not advance prev_tok; prev_hidden already updated above
                continue

            n_consecutive_special = 0
            pending_tok = out   # will be recorded at next step once we have its g115
            prev_tok    = out

        # Flush remaining tokens (batch mode)
        if chunk_tokens == 0 and audio_token_ids:
            pcm = _decode_chunk(audio_token_ids, frame_groups_list)
            if pcm:
                self.last_ttfc_ms = (time.perf_counter() - t_start) * 1000
                yield pcm

        # Flush partial chunk (streaming mode)
        if chunk_tokens > 0 and chunk_ids:
            pcm = _decode_chunk(chunk_ids, chunk_groups_list)
            if pcm:
                if first_chunk:
                    self.last_ttfc_ms = (time.perf_counter() - t_start) * 1000
                    first_chunk = False
                yield pcm

        # ---- Metrics -------------------------------------------------------
        t_end = time.perf_counter()
        if total_audio_tokens > 0:
            decode_time         = t_end - t_decode_start
            audio_dur_s         = total_audio_tokens / AUDIO_TOKENS_PER_SEC
            self.last_rtf       = (t_end - t_start) / audio_dur_s
            self.last_tok_per_s = total_audio_tokens / decode_time

    def generate_sync(
        self, text: str, temperature: float = 0.9, top_p: float = 0.95
    ) -> bytes:
        """Convenience: collect all PCM bytes and return them at once."""
        return b"".join(self.generate(text, temperature=temperature, top_p=top_p))

    @staticmethod
    def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
        """Wrap raw PCM in a WAV container for debugging/playback."""
        from tts_server.codec import Qwen3TTSCodec
        n_samples = len(pcm_bytes) // 2
        header = Qwen3TTSCodec.pcm_to_wav_header(n_samples)
        return header + pcm_bytes
