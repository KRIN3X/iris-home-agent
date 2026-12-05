#!/usr/bin/env python3
"""Words made up from near-silence are not taken as said.

2026-10-31 17:02, the kitchen, nobody in it: the wake word fired on the room,
the local detector opened turns on it, and Gemini transcribed them as "Ciao.",
"I'm going to go to the store." and "I'm going to go to the bathroom." The
"Ciao" closed the conversation, and in between a Danacol was recorded that
Nonno never took.

This drives the real `VoiceTap`, `SignOff` and tool wrapper with turns either
side of `speaker.FAINT_TURN`.

    ./.venv/bin/python test_faint.py
"""

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import sys

import numpy as np
from pipecat.frames.frames import InputAudioRawFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

import bot
import speaker
import tools

RATE = 16000
DOWN = FrameDirection.DOWNSTREAM

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def tone(db: float, seconds: float) -> bytes:
    """A steady sound at `db` dBFS RMS, standing in for a turn's speech."""
    t = np.arange(int(RATE * seconds)) / RATE
    amplitude = 10 ** (db / 20) * np.sqrt(2) * 32768
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.int16).tobytes()


async def hear(tap: speaker.VoiceTap, db: float, seconds: float = 1.6) -> None:
    """One turn: opened and closed by the local detector, the audio between."""
    await tap.process_frame(bot.TurnStartedFrame(), DOWN)
    pcm = tone(db, seconds)
    for i in range(0, len(pcm), 640):
        await tap.process_frame(InputAudioRawFrame(audio=pcm[i: i + 640], sample_rate=RATE, num_channels=1), DOWN)
    await tap.process_frame(bot.TurnStoppedFrame(), DOWN)


def a_tap() -> speaker.VoiceTap:
    tap = speaker.VoiceTap(None, faces=lambda: (), people_in_view=lambda: 0)
    tap._disabled = True  # no voice model needed: this is about loudness

    async def forward(frame, direction=None) -> None:
        pass

    tap.push_frame = forward
    return tap


async def the_tap() -> None:
    print("\nthe voice tap measures every turn")
    tap = a_tap()
    check("nothing heard yet, nothing faint", tap.faint(), False)
    await hear(tap, -71)
    check("a turn at -71 dBFS (the 'Ciao') is too faint to be anybody", tap.faint(), True)
    check("and gives a transcript line no audio", tap.claim_turns(0, float("inf")), [])
    await hear(tap, -35)
    check("somebody talking near the screen is not", tap.faint(), False)
    await hear(tap, -55)
    check("nor from across the kitchen", tap.faint(), False)
    check("whose turns lines can still have", len(tap.claim_turns(0, float("inf"))), 2)
    await hear(tap, -65)
    saved = speaker.time.monotonic
    speaker.time.monotonic = lambda: saved() + speaker.FAINT_SECONDS + 1
    try:
        check("a faint turn long past no longer counts", tap.faint(), False)
    finally:
        speaker.time.monotonic = saved
    tap.forget_turns()
    check("nor once the conversation is over", tap.faint(), False)


async def the_sign_off() -> None:
    print("\nits words neither end the conversation nor become a line")
    faint = [True]
    closed: list = []
    lines: list = []
    cut: list = []
    noise: list = []
    distress: list = []
    pushed: list = []

    async def sign_off(text: str) -> None:
        closed.append(text)

    async def cancel() -> None:
        cut.append(1)

    async def on_noise() -> None:
        noise.append(1)

    watcher = bot.SignOff(
        on_sign_off=sign_off,
        still_open=lambda: True,
        cancel_reply=cancel,
        on_noise=on_noise,
        on_utterance=lines.append,
        faint=lambda: faint[0],
        on_faint=distress.append,
    )

    async def forward(frame, direction=None) -> None:
        pushed.append(frame)

    watcher.push_frame = forward

    def said(text: str) -> TranscriptionFrame:
        return TranscriptionFrame(text=text, user_id="", timestamp="")

    def words() -> list:
        return [f.text for f in pushed if isinstance(f, TranscriptionFrame)]

    await watcher.process_frame(said("Ciao."), FrameDirection.UPSTREAM)
    await asyncio.sleep(bot.BACKSTOP_DELAY + 0.2)
    check("a faint 'Ciao' closes nothing", closed, [])
    check("is kept as no line", lines, [])
    check("is not passed on to the conversation", words(), [])
    check("and the reply to it is cut", cut, [1])
    check("the distress net still hears it", distress, ["Ciao."])
    watcher._blank_run = 0
    await watcher.process_frame(said("I'm going to go to"), FrameDirection.UPSTREAM)
    await watcher.process_frame(said("the store."), FrameDirection.UPSTREAM)
    check("two pieces of one turn are one noise, not two", noise, [])
    await asyncio.sleep(bot.FRAGMENT_GAP + 0.1)
    await watcher.process_frame(said("I'm going to go to the bathroom."), FrameDirection.UPSTREAM)
    check("two faint turns in a row are noise, and close it", noise, [1])

    faint[0] = False
    await watcher.process_frame(said("Che ore sono?"), FrameDirection.UPSTREAM)
    check("words from a turn somebody spoke are taken as before", lines, ["Che ore sono?"])
    check("and passed on", words(), ["Che ore sono?"])

    print("\nwords in neither household language are a mishearing")
    cut.clear()
    await watcher.process_frame(said("¿Qué haces?"), FrameDirection.UPSTREAM)
    check("'¿Qué haces?' (the S9, 11-26) is not passed on", words(), ["Che ore sono?"])
    check("nor kept as a line", lines, ["Che ore sono?"])
    check("and the reply to it is cut", cut, [1])
    for text, want in [
        ("¿Qué opinas ustedes sobre", True),
        ("Hola, ¿cómo estás?", True),
        ("Pero ahora no tengo tiempo", True),
        ("안녕하세요", True),
        ("Però adesso no, grazie.", False),
        ("Come stai? Che fai stasera?", False),
        ("Can you turn the light on?", False),
        ("Sobre", False),
    ]:
        check(f"{text!r} is {'foreign' if want else 'ours'}", bot.foreign(text), want)


async def the_tools() -> None:
    print("\ntools that change things refuse after a faint turn")
    tap = a_tap()
    kitchen = tools.KitchenTools(
        notify=lambda **_: None, speak=lambda *_a: asyncio.sleep(0), working=lambda _b: None, voices=tap,
    )
    names = {s.name for s in kitchen.schemas()}
    check("every tool on the list exists", sorted(tools.CHANGES - names), [])
    check("raising the alert is never refused", "alert_family" in tools.CHANGES, False)

    recorded: list = []

    async def record_habit(**arguments) -> dict:
        recorded.append(arguments)
        return {"ok": True}

    async def check_habit(**arguments) -> dict:
        return {"taken": False}

    kitchen.record_habit = record_habit
    kitchen.check_habit = check_habit
    captured = {}
    kitchen.register(type("LLM", (), {"register_function": lambda _s, n, h: captured.update({n: h})})())

    class Params:
        def __init__(self, **arguments) -> None:
            self.arguments = arguments
            self.results: list = []

        async def result_callback(self, result) -> None:
            self.results.append(result)

    await hear(tap, -63)
    call = Params(person="Grandpa", what="Danacol or Activol")
    await captured["record_habit"](call)
    check("no Danacol is recorded from words nobody said", recorded, [])
    check("the model is told why", call.results, [tools.INAUDIBLE])
    looked = Params(person="Grandpa", what="Danacol")
    await captured["check_habit"](looked)
    check("looking something up still works", looked.results, [{"taken": False}])
    await hear(tap, -38)
    call = Params(person="Grandpa", what="Danacol or Activol")
    await captured["record_habit"](call)
    check("after a turn somebody spoke, it is recorded", (recorded, call.results),
          ([{"person": "Grandpa", "what": "Danacol or Activol"}], [{"ok": True}]))


def the_prompt() -> None:
    print("\nthe instructions")
    check("silence or noise: say nothing, call no tools",
          "If all you hear is silence or noise, say nothing and call no tools" in bot.system_prompt(), True)


async def main() -> int:
    await the_tap()
    await the_sign_off()
    await the_tools()
    the_prompt()
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
