#!/usr/bin/env python3
"""The microphone must stay shut while a tool is running.

Pipecat cancels a function call as soon as the user is heard to start
speaking. That is the right instinct for a chatty assistant and the wrong one
for a kitchen, where the assistant says "let me look" and then any noise at
all — a pan, a second person, the user prompting it again — reads as speech
and kills the call. The work is already in a worker thread by then and cannot
be stopped, so the result turns up much later against a tool call id the model
has abandoned.

So `KitchenTools` claims the floor for the duration of every call. This drives
the real `EchoGate` through the real handler wrapper and counts what gets
through, because the bug was invisible from either side alone.
"""

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import time

from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection

from bot import TOOL_PATIENCE, EchoGate
from tools import KitchenTools

RATE = 16000
FRAME = InputAudioRawFrame(audio=b"\0" * 608, sample_rate=RATE, num_channels=1)


async def speak_at(gate: EchoGate, passed: list) -> None:
    """Twenty frames of someone talking, as the transport would deliver them."""
    for _ in range(20):
        await gate.process_frame(FRAME, FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.01)


async def main() -> None:
    passed: list = []
    gate = EchoGate()

    async def record(frame, direction) -> None:
        passed.append(frame)

    gate.push_frame = record

    def working(busy: bool) -> None:
        gate.hold(TOOL_PATIENCE) if busy else gate.release()

    tools = KitchenTools(
        notify=lambda **_: None,
        speak=lambda _: asyncio.sleep(0),
        working=working,
    )

    # A tool that takes a visible moment, standing in for the camera.
    async def slow() -> dict:
        await asyncio.sleep(0.3)
        return {"ok": True}

    tools.slow = slow
    tools.schemas = lambda: [type("S", (), {"name": "slow"})()]

    delivered: list = []

    class Params:
        arguments: dict = {}

        async def result_callback(self, result):
            delivered.append(result)

    captured = {}
    tools.register(type("LLM", (), {"register_function": lambda _s, n, h: captured.update({n: h})})())

    # Before: the microphone is open and audio flows.
    await speak_at(gate, passed)
    idle = len(passed)

    # During: the tool runs while somebody keeps talking.
    passed.clear()
    call = asyncio.create_task(captured["slow"](Params()))
    await asyncio.sleep(0.02)
    await speak_at(gate, passed)
    during = len(passed)
    await call

    # After: the floor comes back.
    passed.clear()
    await speak_at(gate, passed)
    after = len(passed)

    print(f"before the call: {idle}/20 frames reached the model")
    print(f"during the call: {during}/20")
    print(f"after the call:  {after}/20")
    print(f"tool returned:   {delivered}")

    ok = idle == 20 and during == 0 and after == 20 and delivered == [{"ok": True}]
    print("\nPASS — the floor is held only while the tool runs" if ok else "\nFAIL")


asyncio.run(main())
