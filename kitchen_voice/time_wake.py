#!/usr/bin/env python3
"""Measure how late openWakeWord reports "alexa".

That number decides how much pre-roll the model needs. Too little and the
opening of a question asked in one breath is lost; too much and the wake word
itself gets replayed to the model, which then answers it as if it were a
question.

A synthesised "Alexa" is streamed at real-time speed, exactly as the live path
does, and the gap between the end of the word and the detection is timed.
"""

import asyncio
import json
import os
import time
import urllib.request

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.wake import Detect, Detection

from house import secret

RATE = 16000
FRAME_BYTES = 608  # what the Echo Show's browser actually sends
CACHE = "/tmp/alexa_16k.raw"


def sample() -> bytes:
    """A spoken "Alexa", 16 kHz mono 16-bit, cached between runs."""
    if os.path.exists(CACHE):
        return open(CACHE, "rb").read()

    request = urllib.request.Request(
        "https://api.openai.com/v1/audio/speech",
        data=json.dumps(
            {
                "model": "gpt-4o-mini-tts",
                "voice": "alloy",
                "input": "Alexa",
                "response_format": "pcm",  # 24 kHz mono 16-bit
            }
        ).encode(),
        headers={
            "Authorization": f"Bearer {secret('OPENAI_API_KEY')}",
            "Content-Type": "application/json",
        },
    )
    pcm24 = urllib.request.urlopen(request, timeout=60).read()

    # 24 kHz -> 16 kHz by linear interpolation. Good enough for a wake word.
    source = np.frombuffer(pcm24, dtype=np.int16).astype(np.float32)
    want = int(len(source) * RATE / 24000)
    resampled = np.interp(
        np.linspace(0, len(source) - 1, want), np.arange(len(source)), source
    ).astype(np.int16)
    open(CACHE, "wb").write(resampled.tobytes())
    return resampled.tobytes()


def word_ends_at(pcm: bytes) -> float:
    """Seconds into the clip where the speech stops, by amplitude."""
    audio = np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.float32))
    loud = np.flatnonzero(audio > audio.max() * 0.02)
    return (loud[-1] + 1) / RATE


async def measure(pcm: bytes, lead_silence: float, trail: float) -> float | None:
    client = AsyncTcpClient("127.0.0.1", 10400)
    await client.connect()
    await client.write_event(Detect(names=["alexa"]).event())
    await client.write_event(AudioStart(rate=RATE, width=2, channels=1).event())

    detected = asyncio.Event()
    heard_at = 0.0

    async def reader():
        nonlocal heard_at
        while True:
            event = await client.read_event()
            if event is None:
                return
            if Detection.is_type(event.type):
                heard_at = time.monotonic()
                detected.set()
                return

    task = asyncio.create_task(reader())

    silence = b"\0" * int(lead_silence * RATE) * 2
    stream = silence + pcm + b"\0" * int(trail * RATE) * 2
    ends_at = lead_silence + word_ends_at(pcm)

    started = time.monotonic()
    for offset in range(0, len(stream) - FRAME_BYTES, FRAME_BYTES):
        chunk = stream[offset : offset + FRAME_BYTES]
        await client.write_event(
            AudioChunk(rate=RATE, width=2, channels=1, audio=chunk).event()
        )
        # Real time, because the service's own buffering is part of the answer.
        due = started + (offset + FRAME_BYTES) / 2 / RATE
        await asyncio.sleep(max(0, due - time.monotonic()))

    try:
        await asyncio.wait_for(detected.wait(), timeout=2)
    except asyncio.TimeoutError:
        task.cancel()
        await client.write_event(AudioStop().event())
        await client.disconnect()
        return None

    await client.write_event(AudioStop().event())
    await client.disconnect()
    return heard_at - (started + ends_at)


async def main() -> None:
    pcm = sample()
    print(f'"Alexa" is {len(pcm) / 2 / RATE:.2f}s long, '
          f"speech ends at {word_ends_at(pcm):.2f}s")

    lags = []
    for run in range(5):
        lag = await measure(pcm, lead_silence=1.5, trail=1.5)
        print(f"  run {run + 1}: " + ("missed" if lag is None else f"{lag * 1000:.0f} ms late"))
        if lag is not None:
            lags.append(lag)
        await asyncio.sleep(0.5)

    if lags:
        print(f"\ndetection lands {min(lags) * 1000:.0f}-{max(lags) * 1000:.0f} ms "
              f"after the word ends (median {sorted(lags)[len(lags) // 2] * 1000:.0f} ms)")


asyncio.run(main())
