#!/usr/bin/env python3
"""Iris notices the person she is talking to walking out of the camera's view.

    ./.venv/bin/python test_departure.py

The camera count and the conversation are scripted and the timings shrunk;
nothing here reaches a camera or the model.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio

import bot

passed = failed = 0
AWAY, POLL = 0.3, 0.02


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


class Kitchen:
    def __init__(self) -> None:
        self.count: int | None = 1
        self.awake = True
        self.events: list[str] = []
        self.watch = bot.Departure(
            lambda: self.count, lambda: self.awake, self.walked_off, self.came_back, away=AWAY, poll=POLL
        )
        self.task = asyncio.create_task(self.watch.run())

    async def walked_off(self, seconds: float) -> None:
        self.events.append("walked off")

    async def came_back(self) -> None:
        self.events.append("came back")

    async def wait(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

    def close(self) -> None:
        self.task.cancel()


async def main() -> int:
    print("walking off")
    k = Kitchen()
    await k.wait(0.1)
    k.count = 0
    await k.wait(AWAY * 0.6)
    check("not before the view has been empty long enough", k.events, [])
    await k.wait(AWAY)
    check("then she is told, once", k.events, ["walked off"])
    await k.wait(AWAY * 2)
    check("and only once while they stay away", k.events, ["walked off"])
    k.count = 1
    await k.wait(0.1)
    check("coming back is passed on", k.events, ["walked off", "came back"])
    k.count = 0
    await k.wait(AWAY * 1.6)
    check("walking off again is noticed again", k.events, ["walked off", "came back", "walked off"])
    k.close()

    print("\nnot walking off")
    k = Kitchen()
    await k.wait(0.1)
    for _ in range(4):
        k.count = 0
        await k.wait(AWAY * 0.5)
        k.count = 1
        await k.wait(0.05)
    check("the count flickering to 0 and back is nothing", k.events, [])
    k.count = 0
    for _ in range(4):
        await k.wait(AWAY * 0.5)
        k.watch.heard()
    check("nor an empty view while somebody keeps talking", k.events, [])
    await k.wait(AWAY * 1.6)
    check("until they have been quiet as long", k.events, ["walked off"])
    k.close()

    k = Kitchen()
    k.count = 0
    await k.wait(AWAY * 2)
    check("nobody seen at all (standing in the blind spot by the display) is not a departure", k.events, [])
    k.close()

    k = Kitchen()
    k.count = None
    await k.wait(AWAY * 2)
    check("an unknown count is not an empty room", k.events, [])
    k.close()

    print("\nconversations")
    k = Kitchen()
    await k.wait(0.1)
    k.awake = False
    k.count = 0
    await k.wait(AWAY * 2)
    check("nothing between conversations", k.events, [])
    k.awake = True
    await k.wait(AWAY * 2)
    check("a new conversation starts unarmed: last one's sighting does not count", k.events, [])
    k.count = 1
    await k.wait(0.1)
    k.count = 0
    await k.wait(AWAY * 1.6)
    check("it arms again once they are seen", k.events, ["walked off"])
    k.close()

    check("the instruction asks for one light line and then silence",
          all(w in bot.WALKED_OFF for w in ("stop there", "one short line", "humour", "Then nothing more")), True)
    check("and gives the time gone", "about 15 seconds" in bot.WALKED_OFF.format(seconds=15), True)

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
