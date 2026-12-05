#!/usr/bin/env python3
"""Recording the household saying "Iris" (wake_takes), and its tools.

    ./.venv/bin/python test_wake_takes.py

Synthetic voice-detector verdicts stand in for a microphone; nothing is
recorded from a real one and no message leaves the house.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import stat
import tempfile
import time
import wave
from datetime import datetime, timedelta
from pathlib import Path

import outbox
import tools
import wake_takes
from speaker import Speaker

failures: list[str] = []
PIECE = 512
PIECE_S = PIECE / wake_takes.RATE


def check(ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


class Mic:
    """Feeds a recorder on a clock of its own, a voice-detector chunk at a time."""

    def __init__(self, recorder: wake_takes.Recorder) -> None:
        self.recorder = recorder
        self.now = time.monotonic()

    def run(self, seconds: float, voiced: bool, level: int = 3000) -> None:
        for _ in range(round(seconds / PIECE_S)):
            self.now += PIECE_S
            sample = (level if voiced else 0).to_bytes(2, "little", signed=True)
            self.recorder.feed(sample * PIECE, voiced, self.now)

    def say(self, seconds: float = 0.5, caught: bool = False) -> None:
        self.run(seconds, True)
        if caught:
            self.recorder.detected(self.now + 0.2)
        self.run(0.7, False)


async def recorder_cases(box: Path) -> None:
    print("\nthe recorder")
    rec = wake_takes.Recorder("kitchen")
    mic = Mic(rec)
    mic.say(0.5)
    check(rec.session is None and not rec._recent, "nothing is kept with no session running")

    started = rec.start("Grandpa")
    check(started == {"person": "Grandpa", "number": 1, "of": wake_takes.TARGET}, "a session starts at 1 of 10")
    rec.session.asked_at = mic.now
    mic.run(0.6, False)
    mic.say(0.5, caught=True)
    first = await rec.next(True)
    check(first["last"] == "kept" and first["number"] == 2, "a word said alone is kept")
    path, take = rec.session.kept[0]
    with wave.open(str(path)) as w:
        seconds = w.getnframes() / w.getframerate()
    check(1.3 <= seconds <= 1.6, f"with half a second either side ({seconds:.2f} s)")
    check(take.caught, "and the live model catching it is noted")
    check(stat.S_IMODE(path.stat().st_mode) == 0o600, "the file is owner-only")
    check(stat.S_IMODE(path.parent.stat().st_mode) == 0o700, "and so is its folder")
    check(path.parent == box / "kitchen" / "grandpa", "filed by station and person")

    rec.session.asked_at = mic.now
    mic.say(2.0)
    check((await rec.next(True))["last"].startswith("not kept: too long"), "a sentence is not a take")
    rec.session.asked_at = mic.now
    mic.say(0.5)
    check((await rec.next(False))["last"].startswith("not kept: it was not"), "nor is what the model says was not the word")
    rec.session.asked_at = mic.now
    mic.run(1.0, False)
    check((await rec.next(True))["last"] == "nothing was heard", "silence is said to be silence")

    mic.say(0.5)
    rec.start("Grandpa")
    check(len(rec.session.kept) == 1, "asking again carries on the same session")
    check((await rec.next(True))["last"] == "nothing was heard", "and forgets what was said before it asked")

    rec.session.asked_at = mic.now
    mic.run(0.5, True)
    kept = await rec.next(True)
    check(kept["last"] == "kept", "a take still open when the model moves on is closed and kept")

    while rec.session and len(rec.session.kept) < wake_takes.TARGET:
        rec.session.asked_at = mic.now
        mic.say(0.5, caught=len(rec.session.kept) % 2 == 0)
        report = await rec.next(True)
    check(report.get("done") and report["kept"] == wake_takes.TARGET, "it ends by itself at ten")
    check(report["caught_by_the_current_model"] == 1 + (wake_takes.TARGET - 2) // 2, "counting what the live model caught")
    index = (box / "kitchen" / "grandpa" / "index.jsonl").read_text().splitlines()
    check(len(index) == wake_takes.TARGET, "every take is in the index")
    check(rec.session is None and (await rec.next(True)) is rec._report, "after it, the report stands")

    rec2 = wake_takes.Recorder("bedroom")
    rec2.start("Alex")
    rec2.start("Grandpa")
    await asyncio.sleep(0.6)
    check(rec2.session.person == "Grandpa", "a second person's session replaces the first")

    old = next((box / "kitchen" / "grandpa").glob("*.wav"))
    past = (datetime.now() - timedelta(days=wake_takes.KEEP_DAYS + 1)).timestamp()
    os.utime(old, (past, past))
    check(wake_takes.expire() == 1 and not old.exists(), f"a take older than {wake_takes.KEEP_DAYS} days is deleted")
    check(wake_takes.delete("Grandpa") == wake_takes.TARGET - 1, "deleting someone's takes deletes them all")
    check(not (box / "kitchen" / "grandpa").exists(), "folder and index included")
    await rec2.finish()


async def tool_cases(box: Path) -> None:
    print("\nthe tools")
    told: list[str] = []
    shown: list = []

    async def fake_tell(text: str, media=None) -> dict:
        told.append(text)
        return {"ok": True}

    outbox.tell_owner = fake_tell

    def hands(label: str | None, seen: tuple = ()) -> tuple[tools.KitchenTools, wake_takes.Recorder]:
        async def identify() -> Speaker:
            return Speaker(label, "voice" if label else "unknown", "test")

        rec = wake_takes.Recorder("kitchen")
        hands = tools.KitchenTools(
            notify=lambda **kw: shown.append(kw), speak=lambda *_a, **_k: asyncio.sleep(0),
            working=lambda _: None, identify=identify, takes=rec, in_kitchen=lambda: seen,
        )
        return hands, rec

    rosa, _ = hands("Rosa")
    refused = await rosa.record_wake_word("Nonno")
    check(refused.get("refused") is True, "nobody but Alex starts someone else's")
    nobody, _ = hands(None)
    check((await nobody.record_wake_word("Nonno")).get("refused") is True, "nor does a voice nobody can place")
    nonno, rec = hands("Grandpa")
    started = await nonno.record_wake_word("me")
    check(started.get("number") == 1 and rec.session.person == "Grandpa", "but Nonno may start his own")
    await rec.finish()
    nonno, rec = hands("Grandpa")
    started = await nonno.record_wake_word("Bruno")
    check(started.get("number") == 1 and rec.session.person == "Grandpa", "named by his own name too")
    await rec.finish()
    beside, rec = hands(None, seen=("Grandpa", "Alex"))
    started = await beside.record_wake_word("Bruno")
    check(started.get("number") == 1 and rec.session.person == "Grandpa",
          "and a voice nobody can place may, while Alex is in view (2026-11-22)")
    await rec.finish()

    alex, rec = hands("Alex")
    started = await alex.record_wake_word("Nonno")
    check(started.get("number") == 1 and "do_now" in started, "Alex may, for Nonno")
    check(rec.session.person == "Grandpa", "recorded under Nonno's label")
    check(shown[-1].get("voice_lesson", {}).get("say") is True, "and the display shows the word to say")
    mic = Mic(rec)
    rec.session.asked_at = mic.now
    mic.say(0.5, caught=True)
    step = await alex.next_wake_word(True)
    check(step["last"] == "kept" and "Ancora" in step["do_now"], "after each one she says only 'again'")
    stopped = await alex.finish_wake_recording()
    check(stopped["kept"] == 1 and stopped["ended"] == "they asked to stop", "they can stop it early")
    check(shown[-1] == {"voice_lesson": None}, "which clears the display")
    await asyncio.sleep(0)
    check(any("saying \"Iris\" 1 time" in t for t in told), "and Alex is told what was recorded")

    rosa, _ = hands("Rosa")
    check((await rosa.delete_wake_recordings("Nonno")).get("refused") is True, "nobody deletes someone else's")
    nonno, _ = hands("Grandpa")
    check((await nonno.delete_wake_recordings("me"))["deleted"] == 1, "Nonno can have his own deleted")

    names = {s.name for s in alex.schemas()}
    check({"record_wake_word", "next_wake_word", "finish_wake_recording", "delete_wake_recordings"} <= names,
          "the four tools are offered")


async def gate_cases() -> None:
    print("\nthe wake gate")
    import bot

    rec = wake_takes.Recorder("kitchen")
    gate = bot.WakeGate(takes=rec)
    rec.start("Alex")
    gate._wake()
    gate.takes.detected()
    await gate._sleep("nothing said for a while")
    await asyncio.sleep(0.05)
    check(rec.session is None and rec._report["ended"] == "the conversation ended",
          "the conversation ending ends the recording")


async def main() -> int:
    with tempfile.TemporaryDirectory() as box:
        wake_takes.DIR = Path(box)
        await recorder_cases(Path(box))
        await tool_cases(Path(box))
        await gate_cases()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    for what in failures:
        print(f"  - {what}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
