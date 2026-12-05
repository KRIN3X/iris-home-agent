#!/usr/bin/env python3
"""A Gemini reply that has been cut must not go on playing.

    ./.venv/bin/python test_gemini_drop.py

On 2026-11-17 at 15:54 the kitchen woke to a Spanish video, a faint turn was
judged not said and interrupted, and the reply to it still played for ten
seconds after she had gone to sleep: Gemini has no cancel, and the audio that
came after the interruption went out as usual. No network: the service is built
but never connected, and the server's messages are made up here.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio

os.environ["KITCHEN_VOICE_MODEL"] = "gemini"

import bot  # noqa: E402
from google.genai import types  # noqa: E402
from pipecat.frames.frames import TTSAudioRawFrame, UserStartedSpeakingFrame  # noqa: E402

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def audio() -> types.LiveServerMessage:
    blob = types.Blob(data=b"\0" * 960, mime_type="audio/pcm;rate=24000")
    return types.LiveServerMessage(server_content=types.LiveServerContent(
        model_turn=types.Content(role="model", parts=[types.Part(inline_data=blob)])))


def said(text: str) -> types.LiveServerMessage:
    return types.LiveServerMessage(server_content=types.LiveServerContent(
        output_transcription=types.Transcription(text=text)))


def done() -> types.LiveServerMessage:
    return types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))


def service():
    llm = bot.build_llm()
    out: list = []

    async def push(frame, *_a, **_k) -> None:
        out.append(frame)

    llm.push_frame = push
    llm.broadcast_frame = lambda *a, **k: asyncio.sleep(0)
    return llm, out


def played(out: list) -> int:
    return sum(isinstance(f, TTSAudioRawFrame) for f in out)


async def main() -> int:
    print("\na reply cut part-way")
    llm, out = service()
    await llm._handle_server_message(audio())
    check("audio before the cut plays", played(out), 1)
    llm.drop_reply()
    for message in (audio(), said("Como soy un modelo"), audio()):
        await llm._handle_server_message(message)
    check("audio after the cut does not", played(out), 1)
    check("nor do its words", [f for f in out if type(f).__name__ == "TTSTextFrame"], [])
    await llm._handle_server_message(done())
    await llm._handle_server_message(audio())
    check("the next reply plays once that one is complete", played(out), 2)

    print("\na cut with no reply to follow")
    llm, out = service()
    llm.drop_reply()
    await llm._handle_user_started_speaking(UserStartedSpeakingFrame())
    await llm._handle_server_message(audio())
    check("somebody starting to talk ends it", played(out), 1)

    llm, out = service()
    llm.drop_reply()
    llm.drop_reply(False)
    await llm._handle_server_message(audio())
    check("the house prompting ends it", played(out), 1)

    llm, out = service()
    llm.drop_reply()
    llm._dropping_until -= bot.DROP_REPLY_MAX + 1
    await llm._handle_server_message(audio())
    check("and it lapses on its own", played(out), 1)

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
