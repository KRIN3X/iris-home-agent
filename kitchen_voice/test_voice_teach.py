#!/usr/bin/env python3
"""Teaching voices by voice, through the real frame path and the real model.

    ./.venv/bin/python test_voice_teach.py

Synthetic voices stand in for people, as in test_voice_tap.py, whose cached
audio this reuses. The lesson scenes are the ones that matter: Rosa taught
while the camera can see only Alex (how her profile once became his
voice), Alex talking in the middle of her lesson, and a "lesson" that
was Alex all along.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import tempfile
from pathlib import Path

import numpy as np

import outbox
import speaker
import tools
from speaker import Speaker
from test_voice_tap import ENROL, RATE, TEST, say, tts

ALEX, NONNO, ROSA, STRANGER = "onyx", "ash", "nova", "alloy"
LESSON = ENROL[:4]

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


async def main() -> int:
    if not speaker.MODEL.exists():
        print(f"SKIP: no voice model at {speaker.MODEL}")
        return 0
    speaker.LEAD_SECONDS = 0.0
    sent: list[str] = []

    async def fake_tell(text: str, media=None) -> dict:
        sent.append(text)
        return {"ok": True}

    outbox.tell_owner = fake_tell

    with tempfile.TemporaryDirectory() as box:
        prints = speaker.VoicePrints(store=Path(box))
        faces: list[str] = []
        tap = speaker.VoiceTap(prints, faces=lambda: tuple(faces), people_in_view=lambda: len(faces))

        async def passthrough(frame, direction):
            pass

        tap.push_frame = passthrough

        async def hear(voice: str, text: str, at=None) -> Speaker:
            await say(at or tap, tts(voice, text))
            return await (at or tap).speaker()

        for label, voice in (("Alex", ALEX), ("Grandpa", NONNO)):
            faces[:] = [label]
            for text in ENROL[:9]:
                await hear(voice, text)
        print(f"enrolled by camera: Alex {prints.samples('Alex')}, Nonno {prints.samples('Grandpa')}")

        print("\nlesson: Rosa, with the camera seeing only Alex")
        faces[:] = ["Alex"]
        alex_before = prints.samples("Alex")
        started = tap.start_lesson("Rosa", "Alex")
        check("error" not in started, f"lesson starts {started}")
        for text in LESSON[:2]:
            await hear(ROSA, text)
        await hear(ALEX, "Go on, say a few more things to her.")
        for text in LESSON[2:]:
            await hear(ROSA, text)
        report = await tap.finish_lesson()
        print(f"  report: {report}")
        check(report.get("learned") == 4, "all four of Rosa's sentences kept")
        check(report.get("refused") == 1, "Alex's sentence in the middle left out")
        check(prints.samples("Alex") == alex_before, "the camera taught nobody during the lesson")
        faces[:] = []
        known = [(await hear(ROSA, text)).label for text in TEST]
        check(all(k in ("Rosa", None) for k in known) and "Rosa" in known,
              f"Rosa recognised afterwards by voice alone: {known}")

        print("\nlesson: 'Leo', but only Alex talks")
        faces[:] = ["Alex"]
        tap.start_lesson("Leo", "Alex")
        for text in ENROL[9:13]:
            await hear(ALEX, text)
        report = await tap.finish_lesson()
        print(f"  report: {report}")
        check(not report.get("learned") and prints.samples("Leo") == 0,
              "Alex's own voice did not become Leo's")

        print("\nlesson: one person started, then another")
        tap.start_lesson("Marta", "Alex")
        tap.start_lesson("Leo", "Alex")
        await asyncio.sleep(0.05)
        check(tap._lesson is not None and tap._lesson.person == "Leo",
              "ending the first lesson leaves the second running")
        await tap.finish_lesson()

        print("\ncorrection: a stranger learnt as Marta, then 'that was Leo'")
        faces[:] = ["Marta"]  # the camera sure of Marta, a stranger talking
        await hear(STRANGER, TEST[1])
        check(prints.samples("Marta") == 1, "the camera taught Marta the wrong voice, as it can")
        faces[:] = []
        # The correction itself: under a second, so too short to embed, and it
        # must not be mistaken for the sentence it corrects.
        await say(tap, tts(ALEX, TEST[0])[: RATE])
        fixed = await tap.correct("Leo", "Alex")
        print(f"  report: {fixed}")
        check(fixed.get("moved_from") == "Marta" and prints.samples("Marta") == 0,
              "the sentence left Marta's profile")
        check(prints.samples("Leo") == 1, "and joined Leo's")

        print("\ncorrection: nothing recent to correct")
        tap.forget_turns()
        check("error" in await tap.correct("Grandpa", "Alex"), "refused after a new conversation")

        print("\nthe tools: only Alex may teach")
        caller = {"who": Speaker("Grandpa", "voice")}

        async def identify() -> Speaker:
            return caller["who"]

        shown: list = []
        hands = tools.KitchenTools(
            lambda **k: shown.append(k["voice_lesson"]) if "voice_lesson" in k else None,
            None, lambda b: None, identify=identify, voices=tap,
        )
        refused = await hands.learn_voice("Marta")
        check(refused.get("refused") is True, f"Nonno cannot start a lesson: {refused.get('reason')}")
        check((await hands.correct_speaker("me")).get("refused") is True, "nor correct a speaker")
        caller["who"] = Speaker("Alex", "face")
        await hear(STRANGER, TEST[2])
        await hear(ALEX, TEST[0])
        face_only = await hands.correct_speaker("me")
        check(face_only.get("refused") is True,
              "'that was me' refused when Alex is known only by the camera")
        check((await hands.learn_voice("me")).get("refused") is True,
              "nor train his own voice, the camera's word not being enough")
        caller["who"] = Speaker("Alex", "voice")
        started = await hands.learn_voice("Marta", language="en", start_over=True)
        check(started.get("person") == "Marta" and started.get("read_this") in speaker.PROMPTS["en"],
              f"Alex starts one, with an English sentence to read: {started.get('read_this')}")
        check(shown[-1] and shown[-1]["sentence"] == started["read_this"] and shown[-1]["number"] == 1,
              "and the screen shows it")
        for text in LESSON:
            await hear(STRANGER, text)
            step = await hands.next_voice_sentence()
        done = step if step.get("done") else await hands.finish_voice_lesson()
        await asyncio.sleep(0)
        print(f"  report: {done}")
        check(done.get("learned", 0) >= 2 and prints.samples("Marta") == done["learned"],
              "most of the lesson taught, and the old wrong sample replaced (start_over)")
        check(any("learnt Marta's voice" in m for m in sent), f"Alex told on WhatsApp: {sent[-1:]}")
        check(shown[-1] is None, "and the sentence is gone from the screen")

        print("\nreading lesson: Alex's own voice, in Italian")
        before = prints.samples("Alex")
        # The request itself, still being identified as the lesson starts.
        await say(tap, tts(ALEX, TEST[1]))
        started = await hands.learn_voice("me", language="it")
        check(started.get("person") == "Alex" and started.get("read_this") in speaker.PROMPTS["it"],
              f"his own voice now has a lesson, in Italian: {started.get('read_this')}")
        first = started["read_this"]
        step = await hands.next_voice_sentence()
        check(step.get("last") == "nothing long enough was heard" and step.get("read_this") == first,
              "the request before the lesson is not taken for the first reading")
        await hear(ALEX, ENROL[9])
        step = await hands.next_voice_sentence(read_it=False)
        check(step.get("last", "").startswith("not used") and step.get("read_this") != first,
              "a second miss moves on to the next sentence, nothing kept")
        # The sentences his kitchen profile was learnt from: these two
        # synthetic voices are otherwise as close as Alex 0.81, Nonno
        # 0.79, and a reading that close to Nonno is rightly refused.
        for text in ENROL[:9]:
            await hear(ALEX, text)
            step = await hands.next_voice_sentence()
            if step.get("done"):
                break
        await asyncio.sleep(0)
        print(f"  report: {step}")
        check(step.get("done") is True and step.get("learned", 0) >= 4,
              "it ends by itself, his readings learnt")
        check(prints.samples("Alex") == before + step.get("learned", 0), "added to his voice, not replacing it")
        check(any("learnt your own voice" in m for m in sent), f"and he is told: {sent[-1:]}")

        async def read_lesson(teach, voice: str, texts: list[str], at=None) -> dict:
            step = {}
            for text in texts:
                await hear(voice, text, at)
                step = await teach.next_voice_sentence()
                if step.get("done"):
                    return step
            return await teach.finish_voice_lesson()

        print("\nreading lesson in the bedroom: it stays there")
        room = speaker.StationPrints(prints, "bedroom")
        bedroom = speaker.VoiceTap(room, faces=lambda: (), people_in_view=lambda: None)
        bedroom.push_frame = passthrough
        in_bed = tools.KitchenTools(
            lambda **k: None, None, lambda b: None, identify=identify, voices=bedroom,
        )
        kitchen_before = prints.stored()["Alex"].copy()
        caller["who"] = Speaker("Alex", "station")
        check("read_this" in await in_bed.learn_voice("me", language="en"),
              "Alex, known only as the bedroom's own person, may train his voice there")
        report = await read_lesson(in_bed, ALEX, ENROL[9:13] + TEST + ENROL[:3], bedroom)
        print(f"  report: {report}")
        check(report.get("learned", 0) >= 4 and len(room.stored().get("Alex", ())) == report.get("learned"),
              "his readings are kept for the bedroom")
        check(np.array_equal(prints.stored()["Alex"], kitchen_before), "and the kitchen's profile is untouched")
        check(len(room.load()["Alex"]) == report.get("learned") and "Grandpa" in room.load(),
              "the bedroom matches him by its own samples, everyone else by the kitchen's")

        # In a room that is Alex's, the room vouches for the reader, as it
        # does for everything else there; voices through its microphone have
        # nothing of the kitchen's to be checked against. What Nonno could
        # teach there stays there, and Alex hears of it.
        print("\nreading lesson: Nonno in a room that is Alex's, passing for him")
        guest = speaker.StationPrints(prints, "study")
        study = speaker.VoiceTap(guest, faces=lambda: (), people_in_view=lambda: None)
        study.push_frame = passthrough
        in_study = tools.KitchenTools(lambda **k: None, None, lambda b: None, identify=identify, voices=study)
        await in_study.learn_voice("me", language="it")
        told = len(sent)
        report = await read_lesson(in_study, NONNO, ENROL[:9], study)
        await asyncio.sleep(0)
        print(f"  report: {report}")
        check(np.array_equal(prints.stored()["Alex"], kitchen_before),
              "whatever it taught, the kitchen's Alex is untouched")
        check(len(sent) > told and "your own voice" in sent[-1], f"and Alex is told of it: {sent[-1:]}")

        print("\nreading lesson in the kitchen: Nonno, his voice taken for Alex's")
        caller["who"] = Speaker("Alex", "voice")
        kitchen_before = prints.stored()["Alex"].copy()
        await hands.learn_voice("me", language="it")
        report = await read_lesson(hands, NONNO, ENROL[:9])
        print(f"  report: {report}")
        check(np.array_equal(prints.stored()["Alex"], kitchen_before),
              f"Alex's voice is not changed: {report.get('discarded') or report.get('why_refused')}")

        print("\nmistaken_for: a profile that would swallow someone else's samples")
        nonno = prints.load()["Grandpa"]
        check(prints.mistaken_for("Alex") == {}, "as things are, none of Nonno's samples is taken for Alex")
        swallowed = prints.mistaken_for("Alex", nonno[:6]).get("Grandpa", 0)
        check(swallowed > 0, f"a Alex profile learnt from Nonno would take {swallowed} of his {len(nonno)}")

    print(f"\n{'all good' if not failures else f'{len(failures)} failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
