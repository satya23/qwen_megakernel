"""Pipecat TTSService backed by the Qwen3-TTS megakernel server.

Connects to the WebSocket TTS server (tts_server/server.py) and wraps it
as a Pipecat-compatible TTSService.  Each call to run_tts() opens a WebSocket
connection, streams PCM chunks as TTSAudioRawFrame objects, and closes.

Sample rate: 24000 Hz (Qwen3-TTS native)
Frame size:  one frame per audio token = 4000 bytes = 83 ms

Usage:
    tts = MegakernelTTSService(server_url="ws://localhost:8765/tts")
    pipeline = Pipeline([..., tts, ...])
"""

from __future__ import annotations
import asyncio
import json
from typing import AsyncGenerator, Optional

from pipecat.frames.frames import (
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    ErrorFrame,
)
from pipecat.services.tts_service import TTSService

try:
    import websockets
except ImportError:
    raise ImportError("websockets is required: pip install websockets")

SAMPLE_RATE = 24000
NUM_CHANNELS = 1


class MegakernelTTSService(TTSService):
    """Pipecat TTS service that streams audio from the megakernel TTS server.

    Args:
        server_url:    WebSocket URL of tts_server (e.g. ws://localhost:8765/tts)
        voice:         Optional voice description string passed per request
        sample_rate:   Output audio sample rate (must match server: 24000)
        connect_timeout: Seconds to wait for WebSocket connection
    """

    def __init__(
        self,
        server_url: str = "ws://localhost:8765/tts",
        voice: str = "",
        sample_rate: int = SAMPLE_RATE,
        connect_timeout: float = 5.0,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._server_url       = server_url
        self._voice            = voice
        self._connect_timeout  = connect_timeout

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Stream audio from the megakernel TTS server.

        Yields:
            TTSStartedFrame    — before first audio chunk
            TTSAudioRawFrame   — one per PCM chunk (~83 ms each)
            TTSStoppedFrame    — after last chunk
            ErrorFrame         — if connection or server fails
        """
        if not text.strip():
            return

        yield TTSStartedFrame()

        try:
            async with websockets.connect(
                self._server_url,
                open_timeout=self._connect_timeout,
            ) as ws:
                # Send request
                await ws.send(json.dumps({"text": text, "voice": self._voice}))

                # Stream response frames
                async for message in ws:
                    if isinstance(message, bytes):
                        # Binary message = PCM audio chunk
                        yield TTSAudioRawFrame(
                            audio=message,
                            sample_rate=self._sample_rate,
                            num_channels=NUM_CHANNELS,
                            context_id=context_id,
                        )
                    elif isinstance(message, str):
                        data = json.loads(message)
                        if data.get("error"):
                            yield ErrorFrame(error=f"TTS server error: {data['error']}")
                            return
                        if data.get("done"):
                            # Log performance metrics if available
                            ttfc = data.get("ttfc_ms")
                            rtf  = data.get("rtf")
                            tps  = data.get("tok_per_s")
                            if ttfc:
                                import logging
                                logging.getLogger(__name__).info(
                                    f"TTS metrics: TTFC={ttfc}ms RTF={rtf} tok/s={tps}"
                                )
                            break

        except (websockets.exceptions.WebSocketException, OSError) as exc:
            yield ErrorFrame(error=f"TTS connection failed: {exc}")
            return

        yield TTSStoppedFrame()

    # ------------------------------------------------------------------
    # TTSService interface
    # ------------------------------------------------------------------

    async def set_voice(self, voice: str):
        """Update voice description for subsequent requests."""
        self._voice = voice
