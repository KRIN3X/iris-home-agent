#!/usr/bin/env python3
"""Switching Iris's voice from the portal: kitchen-voice restarts onto it by
itself, and only once nothing a restart would drop is going on.

    ./.venv/bin/python test_voice_switch.py
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import time
import json
import sys
import tempfile
from pathlib import Path

import bot
import house

results = {"pass": 0, "fail": 0}


def check(what: str, got, want) -> None:
    ok = got == want
    results["pass" if ok else "fail"] += 1
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f": got {got!r}, want {want!r}"))


class Harness:
    """bot.watch_voice_choice with the clock shortened, the choice and the
    sessions faked, and SIGTERM caught instead of sent."""

    def __init__(self, chosen: str, folder: Path) -> None:
        self.chosen = chosen
        self.killed = 0
        self.busy: str | None = None
        bot.gemini_voice = lambda: self.chosen
        bot.os.kill = lambda pid, sig: setattr(self, "killed", self.killed + 1)
        bot.VOICE_SWITCH = folder / "voice_switch.json"
        bot.VOICE_LOOK, bot.VOICE_QUIET = 0.05, 0.3
        bot.MODEL = "gemini"
        bot._restarting[0] = False
        bot._sessions.clear()
        bot._sessions["kitchen"] = lambda: self.busy
        self.recorded: list[str] = []
        self.record_seconds = 0.0

        def ensure(voice: str) -> int:
            time.sleep(self.record_seconds)
            self.recorded.append(voice)
            return 6

        bot.cues.ensure = ensure

    def state(self) -> dict:
        return json.loads(bot.VOICE_SWITCH.read_text())

    async def run(self, seconds: float) -> asyncio.Task:
        task = asyncio.create_task(bot.watch_voice_choice())
        await asyncio.sleep(seconds)
        return task


async def main() -> None:
    folder = Path(tempfile.mkdtemp(prefix="voice_switch_"))
    bot.GEMINI_VOICE = "Achernar"
    try:
        print("the same voice: nothing happens")
        h = Harness("Achernar", folder)
        task = await h.run(0.6)
        check("no restart", h.killed, 0)
        check("the state says so", h.state(), {"live": "Achernar", "chosen": "Achernar", "waiting_for": None})
        task.cancel()

        print("a new voice during a conversation waits for it to end")
        h = Harness("Kore", folder)
        h.busy = "a conversation at kitchen"
        task = await h.run(0.6)
        check("no restart while talking", h.killed, 0)
        check("the portal is told why", h.state()["waiting_for"], "a conversation at kitchen")
        check("her hold-on lines in Kore are recorded meanwhile", h.recorded, ["Kore"])
        h.busy = None
        await asyncio.sleep(0.15)
        check("not at the first quiet moment", h.killed, 0)
        await asyncio.sleep(0.9)
        check("restarts once quiet long enough", h.killed, 1)
        check("and says so", h.state(), {"live": "Achernar", "chosen": "Kore", "waiting_for": "restarting now"})
        check("wakes are refused while it goes", bot._restarting[0], True)
        check("the watcher stops", task.done(), True)

        print("talk in between starts the quiet over")
        h = Harness("Kore", folder)
        task = await h.run(0.2)
        h.busy = "a timer at kitchen"
        await asyncio.sleep(0.5)
        check("a timer holds it", (h.killed, h.state()["waiting_for"]), (0, "a timer at kitchen"))
        h.busy = None
        await asyncio.sleep(1.2)
        check("then it goes", h.killed, 1)

        print("a wake word in the last half second wins")
        h = Harness("Kore", folder)
        task = asyncio.create_task(bot.watch_voice_choice())

        async def wake_at_the_last_moment() -> None:
            while not bot._restarting[0]:
                await asyncio.sleep(0.01)
            h.busy = "a conversation at kitchen"

        waker = asyncio.create_task(wake_at_the_last_moment())
        await asyncio.sleep(1.2)
        check("no restart", h.killed, 0)
        check("wakes allowed again", bot._restarting[0], False)
        check("waiting on the conversation", h.state()["waiting_for"], "a conversation at kitchen")
        task.cancel()
        waker.cancel()

        print("the restart waits for the lines to be recorded")
        h = Harness("Kore", folder)
        h.record_seconds = 1.0
        task = await h.run(0.6)
        check("quiet long enough, but the lines are not done", h.killed, 0)
        await asyncio.sleep(0.8)
        check("restarts once they are", (h.killed, h.recorded), (1, ["Kore"]))

        print("the same voice records nothing")
        h = Harness("Achernar", folder)
        task = await h.run(0.3)
        check("nothing recorded", h.recorded, [])
        task.cancel()

        print("on OpenAI the Gemini voice does not matter")
        h = Harness("Kore", folder)
        bot.MODEL = "openai"
        task = await h.run(0.6)
        check("no restart", h.killed, 0)
        check("and no lines recorded", h.recorded, [])
        task.cancel()

        print("the file the portal writes")
        saved = house._GEMINI_VOICE
        house._GEMINI_VOICE = folder / "gemini_voice"
        try:
            check("absent: Achernar", house.gemini_voice(), "Achernar")
            house._GEMINI_VOICE.write_text("Kore\n")
            check("a voice", house.gemini_voice(), "Kore")
            house._GEMINI_VOICE.write_text("Nobody\n")
            check("not a Gemini voice: Achernar", house.gemini_voice(), "Achernar")
        finally:
            house._GEMINI_VOICE = saved
    finally:
        for f in folder.iterdir():
            f.unlink()
        folder.rmdir()
    print(f"\n{results['pass']} passed, {results['fail']} failed")
    sys.exit(1 if results["fail"] else 0)


if __name__ == "__main__":
    asyncio.run(main())
