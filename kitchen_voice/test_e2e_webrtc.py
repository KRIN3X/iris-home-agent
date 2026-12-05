#!/usr/bin/env python3
"""The whole agent, end to end, without the kitchen.

    ./.venv/bin/python test_e2e_webrtc.py [port] [station] ["question"]

Starts nothing itself: point it at a second instance of the server started
with throwaway state, e.g.

    KITCHEN_DISPLAY_WATCH=0 KITCHEN_SCENE_SECONDS=0 KITCHEN_ERRANDS=/tmp/e2e/e.db \
    KITCHEN_HABITS=/tmp/e2e/h.db KITCHEN_MEMORY=/tmp/e2e/m.db KITCHEN_VOICES=/tmp/e2e/v \
    KITCHEN_VOICE_LOG_TRANSCRIPT=1 ./.venv/bin/python server.py --port 7861

Then this connects the way the display does — WebRTC, a data channel that
pings — and speaks into it: silence, "Alexa", a question, silence. The
agent's reply is recorded. What the agent did is in that server's log.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path

import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer, MediaRecorder

from test_voice_tap import tts

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 7861
# Which station to connect as (stations.yaml), as the page's `?at=` does.
STATION = sys.argv[2] if len(sys.argv) > 2 else "kitchen"
QUESTION = sys.argv[3] if len(sys.argv) > 3 else "What's the temperature in Alex's bedroom right now?"
RATE = 24000


def script(path: Path) -> float:
    def quiet(seconds: float) -> np.ndarray:
        return np.zeros(int(RATE * seconds), dtype=np.int16)

    def voice(text: str) -> np.ndarray:
        return np.frombuffer(tts("onyx", text), dtype=np.int16)

    audio = np.concatenate([quiet(2.0), voice("Alexa."), quiet(1.2), voice(QUESTION), quiet(25.0)])
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(audio.tobytes())
    return len(audio) / RATE


async def main() -> int:
    box = Path(tempfile.mkdtemp())
    said, heard = box / "said.wav", box / "reply.wav"
    seconds = script(said)

    pc = RTCPeerConnection()
    player = MediaPlayer(str(said))
    pc.addTrack(player.audio)
    recorder = MediaRecorder(str(heard))
    messages: list[dict] = []

    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            recorder.addTrack(track)

    channel = pc.createDataChannel("kitchen")

    @channel.on("message")
    def on_message(message):
        try:
            messages.append(json.loads(message))
        except ValueError:
            pass

    async def ping():
        while True:
            await asyncio.sleep(1)
            if channel.readyState == "open":
                channel.send("ping")

    await pc.setLocalDescription(await pc.createOffer())
    while pc.iceGatheringState != "complete":
        await asyncio.sleep(0.05)
    offer = json.dumps({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
        "request_data": {"station": STATION},
    }).encode()
    answer = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{PORT}/api/offer", data=offer, headers={"Content-Type": "application/json"}
    ), timeout=15).read())
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
    await recorder.start()
    pinger = asyncio.create_task(ping())

    await asyncio.sleep(seconds + 1)
    pinger.cancel()
    await recorder.stop()
    await pc.close()

    with wave.open(str(heard)) as reply:
        pcm = np.frombuffer(reply.readframes(reply.getnframes()), dtype=np.int16)
        loud = float(np.abs(pcm.astype(np.float32)).mean()) if len(pcm) else 0.0
        speech = float((np.abs(pcm) > 1500).mean()) * len(pcm) / reply.getframerate() / reply.getnchannels()
    transcript = [m["data"] for m in messages if m.get("type") in ("bot-transcription", "bot-llm-text", "user-transcription")]
    server = [m.get("data") for m in messages if m.get("type") == "server-message"]
    print(f"spoke {seconds:.0f}s of audio; got back {speech:.1f}s above speech level (mean {loud:.0f})")
    print(f"display messages: {server}")
    if transcript:
        print("transcript events:", json.dumps(transcript, ensure_ascii=False)[:800])
        if dump := os.environ.get("E2E_TRANSCRIPT"):
            Path(dump).write_text(json.dumps(transcript, ensure_ascii=False))
    print(f"reply audio: {heard}")
    return 0 if speech > 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
