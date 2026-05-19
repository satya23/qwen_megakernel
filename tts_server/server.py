"""FastAPI streaming TTS inference server.

Endpoints:
  WS  /tts            — WebSocket: JSON request in, binary PCM frames out
  POST /tts/sync      — HTTP: returns complete WAV file (debug only)
  GET  /health        — returns {"status": "ok", "position": N}

WebSocket protocol:
  Client → server:  {"text": "...", "voice": "optional voice description"}
  Server → client:  <binary PCM frames at 24 kHz, int16, mono>
                    {"done": true, "ttfc_ms": 22.3, "rtf": 0.08, "tok_per_s": 980}

Usage:
  python -m tts_server.server
  # or from outside the package:
  uvicorn tts_server.server:app --host 0.0.0.0 --port 8765
"""

from __future__ import annotations
import asyncio
import json
import os
import traceback
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

# ---------------------------------------------------------------------------
# Global singletons — loaded once at startup
# ---------------------------------------------------------------------------
_talker_stream: Optional["TalkerStream"] = None
_lock = asyncio.Lock()   # one inference at a time (single GPU)


def _build_stream() -> "TalkerStream":
    """Initialise the megakernel, codec, code_predictor, and (optionally) text backbone."""
    from tts_server.tts_model import MegakernelTalker, MODEL_NAME
    from tts_server.codec import Qwen3TTSCodec
    from tts_server.talker_decoder import TalkerStream
    from tts_server.code_predictor import CodePredictor, load_code_predictor_weights

    model_name = os.environ.get("QWEN3_TTS_MODEL", MODEL_NAME)

    print("[server] Loading MegakernelTalker ...")
    talker = MegakernelTalker(model_name=model_name, verbose=True)

    print("[server] Loading codec ...")
    codec = Qwen3TTSCodec.from_pretrained(model_name)

    print("[server] Loading code_predictor (RVQ groups 1-15) ...")
    cp_weights = load_code_predictor_weights(model_name, verbose=True)
    code_predictor = CodePredictor(cp_weights, device="cuda")

    # Optional: load text backbone for fast batched prefill.
    # Set QWEN3_TTS_FAST_PREFILL=1 to enable (disabled by default; sequential prefill is sufficient).
    text_backbone = None
    if os.environ.get("QWEN3_TTS_FAST_PREFILL", "0") == "1":
        try:
            from transformers import AutoModelForCausalLM
            print("[server] Loading text backbone for fast prefill ...")
            text_backbone = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.bfloat16,
                device_map="cuda",
                trust_remote_code=True,
            )
            text_backbone.eval()
        except Exception as exc:
            print(f"[server] Text backbone load failed ({exc}), falling back to sequential prefill.")

    stream = TalkerStream(
        talker=talker,
        codec=codec,
        text_backbone=text_backbone,
        voice_description=os.environ.get("QWEN3_TTS_VOICE", ""),
        code_predictor=code_predictor,
    )
    print("[server] Ready.")
    return stream


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _talker_stream
    _talker_stream = await asyncio.get_event_loop().run_in_executor(None, _build_stream)
    yield
    # Cleanup on shutdown — nothing to do (CUDA memory freed by GC)


app = FastAPI(title="Qwen3-TTS Megakernel Server", lifespan=lifespan)


# ---------------------------------------------------------------------------
# WebSocket endpoint — primary streaming path
# ---------------------------------------------------------------------------

@app.websocket("/tts")
async def tts_websocket(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_event_loop()

    try:
        raw = await ws.receive_text()
        req = json.loads(raw)
        text  = req.get("text", "")
        voice = req.get("voice", "")

        if not text.strip():
            await ws.send_text(json.dumps({"error": "empty text"}))
            await ws.close()
            return

        async with _lock:
            # Override voice if provided per-request
            _talker_stream.voice_description = voice

            # Run blocking generator in thread pool to free the event loop
            gen = _talker_stream.generate(text)
            first = True
            while True:
                # Fetch next PCM chunk without blocking event loop
                chunk = await loop.run_in_executor(None, _next_or_none, gen)
                if chunk is None:
                    break
                await ws.send_bytes(chunk)
                if first:
                    first = False

        # Send completion metadata
        await ws.send_text(json.dumps({
            "done":      True,
            "ttfc_ms":   round(_talker_stream.last_ttfc_ms or 0, 1),
            "rtf":       round(_talker_stream.last_rtf or 0, 4),
            "tok_per_s": round(_talker_stream.last_tok_per_s or 0, 1),
        }))

    except WebSocketDisconnect:
        pass
    except Exception:
        traceback.print_exc()
        try:
            await ws.send_text(json.dumps({"error": "internal server error"}))
        except Exception:
            pass
    finally:
        await ws.close()


def _next_or_none(gen):
    """Return next value from a synchronous generator, or None if exhausted."""
    try:
        return next(gen)
    except StopIteration:
        return None


# ---------------------------------------------------------------------------
# HTTP sync endpoint — returns a complete WAV file (debugging only)
# ---------------------------------------------------------------------------

@app.post("/tts/sync")
async def tts_sync(body: dict):
    """Synthesize text and return complete WAV file.  Not for production use."""
    text  = body.get("text", "")
    voice = body.get("voice", "")
    loop  = asyncio.get_event_loop()

    async with _lock:
        _talker_stream.voice_description = voice
        pcm = await loop.run_in_executor(
            None, _talker_stream.generate_sync, text
        )

    from tts_server.talker_decoder import TalkerStream
    wav = TalkerStream.pcm_to_wav(pcm)
    return Response(content=wav, media_type="audio/wav")


@app.get("/health")
async def health():
    return {
        "status":   "ok",
        "position": _talker_stream.talker.position if _talker_stream else -1,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "tts_server.server:app",
        host="0.0.0.0",
        port=int(os.environ.get("TTS_PORT", 8765)),
        log_level="info",
    )
