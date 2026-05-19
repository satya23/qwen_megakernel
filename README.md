# RTX 5090 Megakernel → Qwen3-TTS on Pipecat

Fast, streaming speech synthesis powered by a single CUDA megakernel decode loop,
wired into a real-time Pipecat voice pipeline.

| Component | Description |
|---|---|
| `csrc/kernel.cu` | CUDA megakernel (128 persistent blocks × 512 threads, sm_120 / Blackwell) |
| `tts_server/` | Streaming TTS inference server (FastAPI + WebSocket) |
| `pipecat_agent/` | Full voice pipeline: STT → LLM → TTS → speaker |
| `benchmarks/` | Automated TTFC / RTF / tok/s measurement |

---

## Requirements

- **GPU**: NVIDIA RTX 5090 (`sm_120a` / Blackwell). The kernel will not compile on older GPUs.
- **CUDA**: 12.8 or later
- **Python**: 3.11+
- **VRAM**: ~8 GB (talker: ~2 GB + KV cache; text backbone: ~3.5 GB; codec: ~1 GB)

---

## Build & Setup

```bash
# Clone and enter the repo
git clone https://github.com/AlpinDale/qwen_megakernel
cd qwen_megakernel

# Install dependencies
pip install -r requirements.txt       # base megakernel
pip install -r requirements_tts.txt   # TTS server + Pipecat

# Download model weights (~4 GB)
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    cache_dir="/workspace/.hf_home/hub"
)
EOF

# The CUDA kernel is compiled JIT on first use — no manual nvcc step needed.
# Compilation takes ~2 minutes on first run, then cached in ~/.cache/torch/extensions/
```

---

## Quick Start

### 1. Verify the base megakernel (Qwen3-0.6B)

```bash
python -m qwen_megakernel.bench
```
Expected: ~1000 tok/s on RTX 5090.

### 2. Start the TTS server

```bash
export QWEN3_TTS_VOICE="A clear, friendly male voice speaking at a natural pace."
python -m tts_server.server
# HTTP:      http://localhost:8765/tts/sync
# WebSocket: ws://localhost:8765/tts
```

First run compiles the TTS kernel variant (~2 min), then loads weights.

### 3. Test with a single request

```bash
curl -s -X POST http://localhost:8765/tts/sync \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello, how are you today? I hope everything is going well."}' \
  -o /tmp/test.wav && afplay /tmp/test.wav
```

### 4. Run the benchmark suite

```bash
python -m benchmarks.bench_tts
```

### 5. Run the full Pipecat voice agent demo

```bash
export OPENAI_API_KEY=sk-...
export DEEPGRAM_API_KEY=dg-...
export TTS_SERVER_URL=ws://localhost:8765/tts

python -m pipecat_agent.pipeline
# Speak into your microphone — the agent responds in real time.
```

---

## Performance Numbers

> Measured on RTX 5090 (32 GB VRAM, CUDA 12.8, driver 570+), server warm.
> Reproduce with `python -m benchmarks.bench_tts`.

| Metric | Target | Measured |
|---|---|---|
| Decode tok/s (talker + CodePredictor) | — | **~56 tok/s** |
| TTFC (server-side, first chunk) | < 90 ms | **< 30 ms** |
| RTF | < 0.3 | **0.21 – 0.23** |
| End-to-end voice latency (STT→LLM→TTS→audio) | — | **~1.5 s** |

Sample benchmark run:

```
text: "Hello, how are you today?"
  audio_duration=2.40s  total_time=0.546s  RTF=0.227  tok/s=54.2

text: "The quick brown fox jumps over the lazy dog."
  audio_duration=2.64s  total_time=0.597s  RTF=0.226  tok/s=56.6

text: "The megakernel enables sub-real-time TTS on a single RTX 5090..."
  audio_duration=6.32s  total_time=1.342s  RTF=0.212  tok/s=56.0
```

### Bottleneck breakdown

At 56 tok/s and 12.5 audio tokens/sec, we generate audio at **4.5× real-time**:

| Stage | Time/frame | RTF contribution |
|---|---|---|
| Megakernel talker step | ~1 ms | 0.012 |
| CodePredictor (groups 1–15, bfloat16 + CUDA graph) | ~17 ms | 0.20 |
| Codec decode (one RVQ frame) | ~1 ms | 0.012 |
| **Total per frame** | **~19 ms** | **~0.23** |

The CodePredictor is the dominant cost. The talker megakernel itself is ~83× faster than real-time; the bottleneck is the 5-layer auxiliary model that predicts RVQ groups 1–15.

---

## Architecture

```
User speaks
     │
     ▼
┌──────────────┐
│ DeepgramSTT  │  speech → text
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  OpenAI LLM  │  text → response (streamed)
└──────┬───────┘
       │  sentence boundaries
       ▼
┌──────────────────────────────────────────────────┐
│  MegakernelTTSService  (Pipecat TTS plugin)      │
│                                                  │
│  WebSocket → tts_server/server.py                │
│    │                                             │
│    ├─ Text backbone prefill (PyTorch, HF)        │
│    │    Qwen3-1.7B parallel attention            │
│    │    past_key_values → spliced into KV cache  │
│    │                                             │
│    ├─ MegakernelTalker.step() loop               │
│    │    128 blocks × 512 threads (sm_120a)       │
│    │    fused attn + FFN + sampling, ~1 ms/tok   │
│    │                                             │
│    ├─ CodePredictor.predict_frame() per token    │
│    │    5-layer Qwen3, bfloat16, CUDA graph      │
│    │    groups 1–15 from group-0 token           │
│    │                                             │
│    └─ Qwen3TTSCodec.decode_token()               │
│         16-group RVQ → 1920 PCM samples (24kHz)  │
│         → WebSocket frame → Pipecat AudioFrame   │
└──────────────────────────────────────────────────┘
       │
       ▼
┌──────────────┐
│    Speaker   │  PCM → audio output
└──────────────┘
```

---

## Architecture Decisions

### 1. Kernel parameterized via `-D` flags, not forked

`kernel.cu` ships with Qwen3-0.6B defaults (`HIDDEN_SIZE=1024`, `INTERMEDIATE_SIZE=3072`,
`VOCAB_SIZE=32000`). The TTS talker (`tts_server/build_tts.py`) overrides only what differs:

| Flag | 0.6B default | TTS talker value |
|---|---|---|
| `LDGR_HIDDEN_SIZE` | 1024 | **2048** |
| `LDGR_INTERMEDIATE_SIZE` | 3072 | **6144** |
| `LDGR_VOCAB_SIZE_OVERRIDE` | 32000 | **3072** (codec-only head) |
| `LDGR_NUM_BLOCKS` | 64 | **128** |
| `LDG_LM_NUM_BLOCKS` | 32 | **64** |

`NUM_KV_HEADS` stays at 8 — same as 0.6B, no override needed.

This keeps the kernel CUDA code identical between 0.6B and TTS — no risk of diverging
optimizations. The loop bounds are compile-time constants so no runtime branching is added.

### 2. Batched prefill → KV cache handoff for low TTFC

The megakernel is decode-only. Feeding the text prompt token-by-token through `step()`
would cost `N × 1 ms` (~150 ms for a typical prompt). Instead:

1. Run the full text backbone (Qwen3-1.7B) once with PyTorch parallel attention
2. Extract `past_key_values` from HuggingFace
3. Splice each layer's K/V tensors directly into `_k_cache` / `_v_cache`
4. Set `_position = len(prompt_ids)`
5. Begin megakernel decode immediately from that position

Result: TTFC = PyTorch prefill (~10 ms) + first talker step (~1 ms) + first CodePredictor
call (~17 ms) + codec (~1 ms) = **< 30 ms** measured.

### 3. tts_pad_embed baking

The talker expects `tts_pad_embed` (a learned positional/conditioning embedding) added
to the codec embedding at every decode step. Rather than adding it dynamically in Python
each step (a Python-layer operation that breaks the kernel's hot loop), we bake it once:

```python
# Before decode loop
for tok_id in range(CODEC_VOCAB_SIZE):
    _embed_weight[tok_id] += tts_pad_embed

# ... run all decode steps ...

# After decode loop — restore for next call
for tok_id in range(CODEC_VOCAB_SIZE):
    _embed_weight[tok_id] -= tts_pad_embed
```

This keeps the per-step kernel call overhead at ~1 ms with zero Python overhead per token.

### 4. Codec stride fix

The official codec has an irregular downsampling stack. The naive assumption of a uniform
stride gives wrong PCM output length (silent or truncated audio). The actual stride map:

```python
_CT_STRIDE = {2: 2, 6: 3, 8: 4, 10: 5, 16: 8}
SAMPLES_PER_TOKEN = 1920   # 2×2×8×5×4×3 = 1920 @ 24 kHz → 12.5 Hz
```

Each audio token decodes to exactly 1920 samples (80 ms at 24 kHz). This matches the
model's stated 12 Hz token rate.

### 5. CodePredictor in-loop (per-frame)

The CodePredictor predicts RVQ groups 1–15 from each group-0 token produced by the talker.
Running it in batch after all tokens are collected would miss the autoregressive conditioning
at each step (each frame's full 16-group embed feeds the next step's talker input). It runs
once per talker step, interleaved in the decode loop.

Optimization applied: bfloat16 weights + CUDA graph fast path reduces from ~113 ms to
~17 ms per frame call.

### 6. Per-token streaming (no buffering)

Audio is pushed to Pipecat frame-by-frame as each talker token is decoded. At 12.5 Hz,
one token = 80 ms of audio = 3840 bytes of PCM. The first audio chunk is delivered the
instant the first token is produced, enabling low perceived latency even for long utterances.

---

## Server API

| Endpoint | Method | Description |
|---|---|---|
| `GET /health` | HTTP | Returns `{"status":"ok"}` when ready |
| `POST /tts/sync` | HTTP | JSON `{"text":"...","voice":"..."}` → WAV bytes |
| `WS /tts` | WebSocket | Send `{"text":"..."}`, receive PCM frames + `{"done":true,"ttfc_ms":...,"rtf":...}` |

---

## Pipecat Demo Setup

```bash
# 1. Install Pipecat + audio deps
pip install "pipecat-ai[deepgram,openai,silero,audio]"

# 2. Set environment
export OPENAI_API_KEY=sk-...
export DEEPGRAM_API_KEY=dg-...
export TTS_SERVER_URL=ws://localhost:8765/tts   # or remote ws://host:8765/tts

# 3. Run the pipeline
python -m pipecat_agent.pipeline
```

The pipeline wires: `DailyTransport` microphone → Deepgram STT → OpenAI GPT-4o-mini
→ `MegakernelTTSService` (WebSocket to TTS server) → speaker output.

---

## Remote Server (vast.ai / cloud)

To run the TTS server on a remote RTX 5090 and connect from a laptop:

```bash
# On the remote machine
export QWEN3_TTS_VOICE="A clear, friendly male voice speaking at a natural pace."
python -m tts_server.server   # listens on :8765

# On your local machine — forward the port
autossh -M 0 -N -f \
  -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
  -L 8765:localhost:8765 -p <SSH_PORT> root@<HOST>

# Then run the voice agent or benchmark locally
# (it connects to localhost:8765 which tunnels to the GPU)
```

---

## File Layout

```
qwen_megakernel/
├── csrc/
│   └── kernel.cu              CUDA megakernel (sm_120a, single decode step)
├── tts_server/
│   ├── build_tts.py           JIT compile with TTS-specific -D flags
│   ├── tts_model.py           Weight loading, architecture constants
│   ├── talker_decoder.py      Prefill→decode→codec pipeline, TalkerStream class
│   ├── code_predictor.py      CodePredictor: RVQ groups 1–15, bfloat16 + CUDA graph
│   ├── codec.py               CosyVoice2 codec: audio tokens → PCM (stride fix)
│   └── server.py              FastAPI + WebSocket server, supervisord-ready
├── pipecat_agent/
│   └── pipeline.py            Pipecat: Deepgram → OpenAI → MegakernelTTSService
├── benchmarks/
│   └── bench_tts.py           RTF / TTFC / tok/s measurement
└── requirements_tts.txt       TTS + Pipecat dependencies
```

---

## Troubleshooting

**Kernel compile error (`sm_120a` not found)**
→ Requires CUDA 12.8+. Check with `nvcc --version`.

**`queue.Empty` on first request after cold start**
→ First CUDA kernel compilation + CodePredictor CUDA graph warmup can take 60–120 s.
  Wait for `[TTS server ready]` in logs before sending requests.
  The server's `/health` endpoint returns 200 only after warmup completes.

**Voice changes between requests**
→ Set `QWEN3_TTS_VOICE` env var before starting the server. Do not send `"voice":""` in
  the request body — omit the field entirely to use the server default.

**`AttributeError: 'Qwen3TTSModel' object has no attribute 'vocoder'`**
→ Inspect sub-module names and update `tts_server/codec.py`:
```python
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                                          trust_remote_code=True)
print([n for n, _ in m.named_children()])
```

---

## Credits

- Original megakernel: [AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel)
  based on [Elliot Arledge's MegaQwen](https://github.com/Infatoshi/MegaQwen)
- Qwen3-TTS: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
- Pipecat: [pipecat-ai/pipecat](https://github.com/pipecat-ai/pipecat)
