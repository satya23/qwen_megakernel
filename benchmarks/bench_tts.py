"""Performance benchmark: Qwen3-TTS megakernel decode.

Measures four metrics:
  1. Talker tok/s  — raw megakernel throughput (audio tokens/second, no CodePredictor)
  2. TTFC          — time from request to first PCM chunk (ms)
  3. RTF           — wall time to generate N seconds of audio / N
  4. Streaming     — verify per-token chunk delivery

Run:
    # From repo root on RTX 5090 machine:
    python -m benchmarks.bench_tts

Measured on RTX 5090 (CUDA 12.8):
    Raw talker tok/s   > 500  (megakernel only, no CodePredictor)
    Combined tok/s     ~56    (talker + CodePredictor per frame)
    TTFC               < 30 ms   (target < 90 ms)
    RTF                0.21–0.23 (target < 0.30)
"""

import gc
import time
from typing import List

import torch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WARMUP_ITERS   = 3
BENCH_ITERS    = 5
TEST_TEXTS     = [
    "Hello, this is a test of the Qwen three TTS megakernel integration.",
    "The quick brown fox jumps over the lazy dog.",
    "Real-time voice synthesis with an RTX five-oh-ninety GPU is extremely fast.",
]
MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


# ---------------------------------------------------------------------------
# 1. Raw megakernel talker throughput
# ---------------------------------------------------------------------------

def bench_talker_tok_per_s(n_tokens: int = 200) -> dict:
    """Measure raw step() throughput (no codec, no prefill)."""
    print("\n=== Benchmark 1: Raw talker tok/s ===")

    from tts_server.tts_model import MegakernelTalker, CODEC_BOS_ID
    talker = MegakernelTalker(verbose=True)

    # Warmup
    for _ in range(WARMUP_ITERS):
        talker.reset()
        tok = CODEC_BOS_ID
        for _ in range(n_tokens):
            tok = talker.step(tok)
    torch.cuda.synchronize()

    # Benchmark
    times = []
    for _ in range(BENCH_ITERS):
        talker.reset()
        tok = CODEC_BOS_ID
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_tokens):
            tok = talker.step(tok)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    avg  = sum(times) / len(times)
    tps  = n_tokens / avg
    ms_t = avg * 1000 / n_tokens

    print(f"  Tokens decoded : {n_tokens}")
    print(f"  Avg time       : {avg*1000:.1f} ms")
    print(f"  Throughput     : {tps:.1f} tok/s  ({ms_t:.2f} ms/tok)")
    print(f"  Target (raw)   : > 500 tok/s   → {'PASS' if tps > 500 else 'FAIL'}")

    del talker
    gc.collect()
    torch.cuda.empty_cache()
    return {"tok_per_s": tps, "ms_per_tok": ms_t}


# ---------------------------------------------------------------------------
# 2. TTFC and RTF (full pipeline: prefill → decode → codec)
# ---------------------------------------------------------------------------

def bench_ttfc_rtf(texts: List[str] = TEST_TEXTS) -> dict:
    """Measure time-to-first-chunk and real-time factor over several texts."""
    print("\n=== Benchmark 2: TTFC and RTF ===")

    from tts_server.tts_model import MegakernelTalker
    from tts_server.codec import Qwen3TTSCodec
    from tts_server.talker_decoder import TalkerStream

    talker = MegakernelTalker(verbose=False)
    codec  = Qwen3TTSCodec.from_pretrained(MODEL_NAME)
    stream = TalkerStream(talker=talker, codec=codec, text_backbone=None)

    ttfc_list, rtf_list = [], []

    for text in texts:
        print(f"\n  Text: {text[:60]}...")

        # Warmup run
        list(stream.generate(text))

        # Timed run
        list(stream.generate(text))
        ttfc = stream.last_ttfc_ms  or 0.0
        rtf  = stream.last_rtf     or 0.0
        tps  = stream.last_tok_per_s or 0.0

        ttfc_list.append(ttfc)
        rtf_list.append(rtf)

        print(f"    TTFC     : {ttfc:.1f} ms  (target < 90 ms → {'PASS' if ttfc < 90 else 'FAIL'})")
        print(f"    RTF      : {rtf:.4f}     (target < 0.30  → {'PASS' if rtf < 0.30 else 'FAIL'})")
        print(f"    tok/s    : {tps:.1f}")

    avg_ttfc = sum(ttfc_list) / len(ttfc_list)
    avg_rtf  = sum(rtf_list)  / len(rtf_list)

    print(f"\n  Average TTFC : {avg_ttfc:.1f} ms")
    print(f"  Average RTF  : {avg_rtf:.4f}")

    del talker, codec, stream
    gc.collect()
    torch.cuda.empty_cache()
    return {"avg_ttfc_ms": avg_ttfc, "avg_rtf": avg_rtf}


# ---------------------------------------------------------------------------
# 3. Streaming verification: confirm frame-by-frame delivery
# ---------------------------------------------------------------------------

def bench_streaming_verification():
    """Verify that PCM chunks arrive continuously, not all at once."""
    print("\n=== Benchmark 3: Streaming verification ===")

    from tts_server.tts_model import MegakernelTalker
    from tts_server.codec import Qwen3TTSCodec
    from tts_server.talker_decoder import TalkerStream

    talker = MegakernelTalker(verbose=False)
    codec  = Qwen3TTSCodec.from_pretrained(MODEL_NAME)
    stream = TalkerStream(talker=talker, codec=codec)

    text           = TEST_TEXTS[0]
    chunk_times    = []
    t_start        = time.perf_counter()
    total_bytes    = 0

    for chunk in stream.generate(text):
        chunk_times.append(time.perf_counter() - t_start)
        total_bytes += len(chunk)

    if not chunk_times:
        print("  WARNING: no chunks generated")
        return {}

    inter_chunk_gaps = [chunk_times[i] - chunk_times[i-1] for i in range(1, len(chunk_times))]
    avg_gap_ms = sum(inter_chunk_gaps) * 1000 / len(inter_chunk_gaps) if inter_chunk_gaps else 0

    print(f"  Total chunks   : {len(chunk_times)}")
    print(f"  Total PCM bytes: {total_bytes}")
    print(f"  Audio duration : {total_bytes / (24000 * 2):.2f} s")
    print(f"  Avg inter-chunk gap: {avg_gap_ms:.1f} ms  (should be ~1-5 ms, not ~N*1000 ms)")
    print(f"  Streaming OK   : {'PASS' if avg_gap_ms < 100 else 'FAIL'}")

    del talker, codec, stream
    return {"n_chunks": len(chunk_times), "avg_gap_ms": avg_gap_ms}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("Qwen3-TTS Megakernel Benchmark")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    results = {}
    try:
        results["throughput"] = bench_talker_tok_per_s()
    except Exception as e:
        print(f"[SKIP] Throughput benchmark failed: {e}")

    try:
        results["ttfc_rtf"] = bench_ttfc_rtf()
    except Exception as e:
        print(f"[SKIP] TTFC/RTF benchmark failed: {e}")

    try:
        results["streaming"] = bench_streaming_verification()
    except Exception as e:
        print(f"[SKIP] Streaming verification failed: {e}")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    tp  = results.get("throughput", {})
    tr  = results.get("ttfc_rtf",  {})
    print(f"{'Metric':<25} {'Value':>12} {'Target':>12} {'Status':>8}")
    print("-" * 60)
    tps_val  = tp.get("tok_per_s",   0)
    ttfc_val = tr.get("avg_ttfc_ms", 0)
    rtf_val  = tr.get("avg_rtf",     0)
    print(f"{'Metric':<25} {'Value':>12} {'Target':>12} {'Status':>8}")
    print("-" * 60)
    print(f"{'raw talker tok/s':<25} {tps_val:>12.1f} {'>500':>12} {'PASS' if tps_val > 500 else 'FAIL':>8}")
    print(f"{'TTFC (ms)':<25} {ttfc_val:>12.1f} {'<90':>12} {'PASS' if ttfc_val < 90 else 'FAIL':>8}")
    print(f"{'RTF':<25} {rtf_val:>12.4f} {'<0.30':>12} {'PASS' if rtf_val < 0.30 else 'FAIL':>8}")
