#!/usr/bin/env python3
"""Does the realtime API give us a number for "how sure are you"?

The question matters because the obvious answer — prompt the model to ask when
unsure — relies on the model's own judgement, and it would be better to have a
measurement. The Realtime API documents an `include` field on the session, and
`item.input_audio_transcription.logprobs` is the candidate.

This sends the same sentence twice, once clean and once buried in noise, and
dumps whatever the server says about each. If logprobs come back, the noisy
one should score visibly worse; if they do not come back at all, there is no
confidence signal to build on and the prompt is the only lever.
"""

import asyncio
import base64
import json
import os
import urllib.request

import numpy as np
import websockets

from house import secret

RATE = 24000  # the realtime API's native rate, so no resampling in the way
MODEL = "gpt-realtime-2.1"
SENTENCE = "Add rice and tomatoes to the shopping list"
CACHE = "/tmp/confidence_probe.raw"


def say(text: str) -> bytes:
    if os.path.exists(CACHE):
        return open(CACHE, "rb").read()
    request = urllib.request.Request(
        "https://api.openai.com/v1/audio/speech",
        data=json.dumps(
            {
                "model": "gpt-4o-mini-tts",
                "voice": "alloy",
                "input": text,
                "response_format": "pcm",
            }
        ).encode(),
        headers={
            "Authorization": f"Bearer {secret('OPENAI_API_KEY')}",
            "Content-Type": "application/json",
        },
    )
    pcm = urllib.request.urlopen(request, timeout=60).read()
    open(CACHE, "wb").write(pcm)
    return pcm


def bury(pcm: bytes, noise: float) -> bytes:
    """Mix in hiss, standing in for a kitchen that is not listening politely."""
    clean = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    rng = np.random.default_rng(0)
    hiss = rng.normal(0, np.abs(clean).mean() * noise, len(clean))
    return np.clip(clean * 0.6 + hiss, -32768, 32767).astype(np.int16).tobytes()


async def transcribe(audio: bytes, label: str, model: str = "gpt-realtime-whisper") -> None:
    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    async with websockets.connect(
        url, additional_headers={"Authorization": f"Bearer {secret('OPENAI_API_KEY')}"}
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["text"],
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": RATE},
                        # Manual commit, so the clip is one clean turn.
                        "turn_detection": None,
                        "transcription": {"model": model},
                    }
                },
                "include": ["item.input_audio_transcription.logprobs"],
            },
        }))

        for offset in range(0, len(audio), 24000):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio[offset:offset + 24000]).decode(),
            }))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        print(f"\n--- {label} / {model} ---")
        while True:
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            except asyncio.TimeoutError:
                print("  (no transcription event arrived)")
                return

            kind = event.get("type", "")
            if kind == "error":
                print(f"  error: {event['error'].get('message')}")
                return
            if kind == "session.updated":
                print(f"  session include = {event['session'].get('include')}")
            if "input_audio_transcription.completed" not in kind:
                continue

            print(f"  transcript: {event.get('transcript', '').strip()!r}")
            extra = sorted(set(event) - {"event_id", "type", "item_id",
                                         "content_index", "transcript"})
            print(f"  other fields on the event: {extra or 'none'}")

            probs = event.get("logprobs")
            if probs:
                values = [t["logprob"] for t in probs]
                mean = sum(values) / len(values)
                print(f"  {len(values)} tokens, mean logprob {mean:.3f} "
                      f"(~{np.exp(mean) * 100:.1f}% per token), worst {min(values):.3f}")
                worst = sorted(probs, key=lambda t: t["logprob"])[:3]
                print("  least certain: " +
                      ", ".join(f"{t['token']!r} {np.exp(t['logprob']) * 100:.0f}%"
                                for t in worst))
            return


async def main() -> None:
    clean = say(SENTENCE)
    print(f'saying: "{SENTENCE}" ({len(clean) / 2 / RATE:.1f}s)')
    for model in ("gpt-realtime-whisper", "gpt-4o-transcribe", "whisper-1"):
        await transcribe(clean, "clean", model)
        await transcribe(bury(clean, noise=3.0), "buried in noise", model)


asyncio.run(main())
