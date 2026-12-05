#!/usr/bin/env python3
"""Speaker identification through the real frame path, with the real model.

    ./.venv/bin/python test_voice_tap.py

Two synthetic voices stand in for two people: enrolled in English the way
the kitchen enrols them (one recognised face, nobody else in view), then
identified from Italian sentences with the camera unable to help. The audio
is generated once with OpenAI's TTS and cached in `.cache/voices/`, so later
runs need no network.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from pipecat.frames.frames import (
    InputAudioRawFrame,
    ProposedUserStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

import speaker
from house import secret

CACHE = Path(__file__).with_name(".cache") / "voices"
RATE = 24000  # what the TTS endpoint returns as pcm
FRAME_BYTES = 960  # 20 ms at 24 kHz, 16-bit mono

VOICES = {"Alex": "onyx", "Grandpa": "ash"}
ENROL = [
    "Could you set a timer for ten minutes for the pasta, please?",
    "What's the temperature like in the house this evening?",
    "Turn the television off in the kitchen, I'm going out.",
    "Remind me to call the garage tomorrow morning about the car.",
    "Have I taken my tablets today? I can't remember.",
    "Put milk and olive oil on the shopping list.",
    "Is anybody upstairs at the moment, do you know?",
    "Thanks, that's everything for now, goodnight.",
    "What time is sunset today, and is it going to rain?",
    # The kitchen learns from whatever is said in it, which is both
    # languages; a profile built from English alone is measurably weaker on
    # Italian (2 of 6 named, against the run below).
    "Metti un timer di venti minuti per il sugo, grazie.",
    "Che tempo fa domani mattina? Devo uscire presto.",
    "Spegni la luce in cucina, vado a dormire.",
    "Aggiungi il pane e le uova alla lista della spesa.",
]
TEST = [
    "Accendi la televisione di sopra, per favore.",
    "Che ore sono adesso? Ho perso la cognizione del tempo.",
    "Ho già preso la pastiglia del mattino stamattina?",
]


def tts(voice: str, text: str) -> bytes:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{voice}-{hashlib.sha1(text.encode()).hexdigest()[:12]}.pcm"
    if not path.exists():
        request = urllib.request.Request(
            "https://api.openai.com/v1/audio/speech",
            data=json.dumps(
                {"model": "gpt-4o-mini-tts", "voice": voice, "input": text, "response_format": "pcm"}
            ).encode(),
            headers={"Authorization": f"Bearer {secret('OPENAI_API_KEY')}", "Content-Type": "application/json"},
        )
        path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
    return path.read_bytes()


async def say(tap: speaker.VoiceTap, pcm: bytes) -> None:
    """One utterance as the pipeline delivers it: the user aggregator's
    resolved start and stop, sent back upstream past the tap."""
    await tap.process_frame(UserStartedSpeakingFrame(), FrameDirection.UPSTREAM)
    for i in range(0, len(pcm), FRAME_BYTES):
        frame = InputAudioRawFrame(audio=pcm[i : i + FRAME_BYTES], sample_rate=RATE, num_channels=1)
        await tap.process_frame(frame, FrameDirection.DOWNSTREAM)
    await tap.process_frame(UserStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    # A second report of the same event must not cut a second segment.
    await tap.process_frame(ProposedUserStoppedSpeakingFrame(), FrameDirection.UPSTREAM)


async def main() -> int:
    if not speaker.MODEL.exists():
        print(f"SKIP: no voice model at {speaker.MODEL}")
        return 0
    # The tap trims its buffer by wall-clock time, and these frames arrive far
    # faster than real time, so the lead-in is irrelevant here.
    speaker.LEAD_SECONDS = 0.0
    with tempfile.TemporaryDirectory() as box:
        prints = speaker.VoicePrints(store=Path(box))
        faces: list[str] = []
        identified: list[speaker.Speaker] = []

        async def heard(who: speaker.Speaker) -> None:
            identified.append(who)

        tap = speaker.VoiceTap(
            prints,
            faces=lambda: tuple(faces),
            people_in_view=lambda: len(faces),
            on_identified=heard,
        )

        async def passthrough(frame, direction):
            pass

        tap.push_frame = passthrough

        # Enrolment: each person alone in front of the camera. Nonno goes
        # second, so for his first sentences only Alex has a profile —
        # the moment a single voiceprint used to swallow every male voice.
        mistaken_in_enrolment = []
        for label, voice in VOICES.items():
            faces[:] = [label]
            for text in ENROL:
                await say(tap, tts(voice, text))
                who = await tap.speaker()
                if who.label not in (label, None):
                    mistaken_in_enrolment.append(f"{voice} taken for {who.label}")
        counts = {label: prints.samples(label) for label in VOICES}
        print(f"enrolled: {counts}")
        print(f"  {'ok  ' if not mistaken_in_enrolment else 'FAIL'} nobody mistaken for someone else while enrolling {mistaken_in_enrolment}")

        # Identification: the camera sees nobody, so only the voice can say.
        faces[:] = []
        right = wrong = 0
        for label, voice in VOICES.items():
            for text in TEST:
                identified.clear()
                await say(tap, tts(voice, text))
                who = await tap.speaker()
                right += who.label == label
                wrong += who.label not in (label, None)
                mark = "ok  " if who.label == label else "FAIL" if who.label else "--  "
                print(f"  {mark} {voice} as {label}: {who.label} by {who.source} ({who.detail})")

        # Someone the house has never heard, with Alex in view: the
        # camera may not vouch for him when his voice says otherwise.
        faces[:] = ["Alex"]
        await say(tap, tts("nova", TEST[0]))
        stranger = await tap.speaker()
        print(
            f"  {'ok  ' if stranger.label is None else 'FAIL'} a stranger beside Alex is "
            f"not taken for him: {stranger.label} ({stranger.detail})"
        )

    total = len(VOICES) * len(TEST)
    enrolled = all(c >= speaker.MATURE for c in counts.values())
    print(
        f"\n{right}/{total} identified by voice alone, {wrong} wrongly, "
        f"{total - right - wrong} left unknown; profiles {'mature' if enrolled else 'NOT mature'}"
    )
    # Unknown is safe — it is treated as a stranger. A wrong name is not.
    safe = wrong == 0 and not mistaken_in_enrolment and stranger.label is None
    return 0 if safe and enrolled and right >= 1 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
