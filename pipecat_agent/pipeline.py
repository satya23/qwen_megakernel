"""Full Pipecat voice agent demo: STT → LLM → Megakernel TTS → audio output.

Run:
    # 1. Start the TTS server in one terminal:
    python -m tts_server.server

    # 2. Run the voice agent in another terminal:
    python -m pipecat_agent.pipeline

Environment variables:
    OPENAI_API_KEY     — required for LLM
    DEEPGRAM_API_KEY   — required for STT (or swap with another STT service)
    TTS_SERVER_URL     — defaults to ws://localhost:8765/tts

Pipeline:
    Microphone → DeepgramSTTService → OpenAILLMService → MegakernelTTSService → Speaker
"""

import asyncio
import os
import sys

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.deepgram.stt import DeepgramSTTService

from pipecat_agent.tts_service import MegakernelTTSService

# System prompt: controls the LLM persona
SYSTEM_PROMPT = (
    "You are a helpful, friendly voice assistant. "
    "Keep your answers brief — one or two sentences. "
    "Do not use markdown, bullet points, or special symbols."
)

TTS_SERVER_URL = os.environ.get("TTS_SERVER_URL", "ws://localhost:8765/tts")


async def run_voice_agent():
    # ---- Transport (microphone + speaker) ---------------------------------
    transport = LocalAudioTransport(
        LocalAudioParams(
            audio_in_enabled=True,   # microphone
            audio_out_enabled=True,  # speaker
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            vad_audio_passthrough=True,
        )
    )

    # ---- Services ---------------------------------------------------------
    stt = DeepgramSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
    )

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        model="gpt-4o-mini",
    )

    tts = MegakernelTTSService(
        server_url=TTS_SERVER_URL,
        voice="",   # default voice; set to a description like "male, deep, calm"
    )

    # ---- Context / system prompt ------------------------------------------
    from pipecat.services.openai.llm import OpenAILLMContext
    from pipecat.processors.aggregators.openai_llm_context import (
        OpenAILLMContextAggregator,
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    context  = OpenAILLMContext(messages=messages)
    context_aggregator = llm.create_context_aggregator(context)

    # ---- Pipeline ---------------------------------------------------------
    pipeline = Pipeline([
        transport.input(),           # microphone frames
        stt,                         # speech → text
        context_aggregator.user(),   # accumulate user turn
        llm,                         # text → LLM response tokens
        tts,                         # text tokens → PCM audio stream
        transport.output(),          # PCM → speaker
        context_aggregator.assistant(),
    ])

    # ---- Run --------------------------------------------------------------
    task   = PipelineTask(pipeline, PipelineParams(allow_interruptions=True))
    runner = PipelineRunner()

    print("Voice agent running. Speak into the microphone. Ctrl-C to stop.")
    await runner.run(task)


if __name__ == "__main__":
    missing = [v for v in ("OPENAI_API_KEY", "DEEPGRAM_API_KEY") if not os.environ.get(v)]
    if missing:
        print(f"Error: missing environment variables: {', '.join(missing)}")
        sys.exit(1)

    asyncio.run(run_voice_agent())
