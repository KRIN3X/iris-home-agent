#!/usr/bin/env python3
"""A station's own wake word service (stations.yaml `wake_port`), and the
shared one taking over when that is not running. Local sockets only."""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import shutil
import socket
import sys
import tempfile
from pathlib import Path

from wyoming.event import async_read_event, async_write_event
from wyoming.info import Attribution, Describe, Info, WakeModel, WakeProgram
from wyoming.wake import Detect

import bot
import house

FAILED: list[str] = []
PASSED = 0


def check(name, got, want) -> None:
    global PASSED
    if got == want:
        PASSED += 1
        print(f"  ok   {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL {name}\n       got  {got!r}\n       want {want!r}")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def service() -> tuple[asyncio.Server, int, list[int]]:
    """Accepts connections and counts them; never detects anything."""
    seen: list[int] = []

    async def accept(reader, writer):
        seen.append(1)
        try:
            await reader.read()
        finally:
            writer.close()

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], seen


async def connected(gate: bot.WakeGate) -> int:
    await gate._connect()
    await asyncio.sleep(0.1)
    port = gate._port
    for task in (gate._sender, gate._reader):
        task.cancel()
    await gate._client.disconnect()
    return port


async def main() -> None:
    bot.WAKE_HOST = "127.0.0.1"
    bot.WAKE_DESCRIBE_SECONDS = 0.2
    shared, shared_port, shared_seen = await service()
    own, own_port, own_seen = await service()
    bot.WAKE_PORT = shared_port

    check("a station without its own uses the shared service",
          (await connected(bot.WakeGate(station="kitchen")), len(shared_seen)), (shared_port, 1))
    check("a station with its own uses that one",
          (await connected(bot.WakeGate(station="bedroom", port=own_port)), len(own_seen), len(shared_seen)),
          (own_port, 1, 1))
    check("and falls back to the shared one when it is not running",
          (await connected(bot.WakeGate(station="bedroom", port=free_port())), len(shared_seen)),
          (shared_port, 2))

    shared.close()
    own.close()
    try:
        await bot.WakeGate(station="kitchen")._connect()
        refused = False
    except OSError:
        refused = True
    check("with the shared one down too, the error still surfaces", refused, True)

    await switching()


async def listener(models: list[str] | None = None) -> tuple[asyncio.Server, int, list[list[str]]]:
    """Records the names each connection asks to be listened for; with
    `models`, answers Describe the way wyoming-openwakeword does."""
    asked: list[list[str]] = []

    async def accept(reader, writer):
        try:
            while (event := await async_read_event(reader)) is not None:
                if Detect.is_type(event.type):
                    asked.append(Detect.from_event(event).names or [])
                if Describe.is_type(event.type) and models is not None:
                    attribution = Attribution(name="", url="")
                    info = Info(wake=[WakeProgram(
                        name="openwakeword", description="", attribution=attribution,
                        installed=True, version="2.1.0",
                        models=[WakeModel(name=m, description=m, attribution=attribution,
                                          installed=True, version="", languages=[], phrase=m)
                                for m in models])])
                    await async_write_event(info.event(), writer)
        finally:
            writer.close()

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], asked


async def switching() -> None:
    """The portal's Alexa switch: kitchen_voice/wake_words, followed live."""
    print("\nthe wake word list")
    tmp = Path(tempfile.mkdtemp(prefix="wake_words_"))
    house._WAKE_WORDS = tmp / "wake_words"
    os.environ.pop("KITCHEN_VOICE_WAKE_WORD", None)
    check("no file: alexa, as before", house.wake_words(), ("alexa",))
    house._WAKE_WORDS.write_text("iris, alexa ,iris\n")
    check("the file wins, tidied", house.wake_words(), ("iris", "alexa"))
    house._WAKE_WORDS.write_text(" , \n")
    check("an empty file still leaves a wake word", house.wake_words(), ("alexa",))

    import stations

    yaml_file = tmp / "stations.yaml"
    yaml_file.write_text(
        "kitchen: {area: kitchen, name: the kitchen, device: x}\n"
        "bedroom: {area: bedroom, name: the bedroom, device: y, wake_words: [Iris]}\n"
    )
    saved_path, saved_cache = stations.PATH, stations._cache
    stations.PATH, stations._cache = yaml_file, (None, {})
    try:
        house._WAKE_WORDS.write_text("iris,alexa\n")
        check("a station with no list hears them all", house.wake_words("kitchen"), ("iris", "alexa"))
        check("the bedroom hears only 'iris' (11-26)", house.wake_words("bedroom"), ("iris",))
        house._WAKE_WORDS.write_text("alexa\n")
        check("and keeps it even when the house has gone back to 'alexa'", house.wake_words("bedroom"), ("iris",))
    finally:
        stations.PATH, stations._cache = saved_path, saved_cache

    server, port, asked = await listener()
    bot.WAKE_PORT = port
    told: list[tuple[str, ...]] = []
    gate = bot.WakeGate(station="kitchen", on_words=told.append)
    house._WAKE_WORDS.write_text("iris\n")
    await gate._connect()
    await asyncio.sleep(0.1)
    check("asks the service for iris only", (asked, gate.words), ([["iris"]], ("iris",)))

    gate._words_checked = 0.0
    gate._recheck_words()
    check("unchanged: no new connection", (gate._rewiring, len(asked)), (None, 1))

    house._WAKE_WORDS.write_text("iris,alexa\n")
    gate._recheck_words()
    check("checked at most every WAKE_RECHECK seconds", gate._rewiring, None)
    gate._words_checked = 0.0
    gate._recheck_words()
    await gate._rewiring
    await asyncio.sleep(0.1)
    check("changed: a new connection asks for both",
          (asked, gate.words, told), ([["iris"], ["iris", "alexa"]], ("iris", "alexa"), [("iris", "alexa")]))

    server.close()
    bot.WAKE_PORT = free_port()
    gate._own_port = bot.WAKE_PORT
    house._WAKE_WORDS.write_text("iris\n")
    gate._words_checked = 0.0
    gate._recheck_words()
    await gate._rewiring
    check("a failed reconnect keeps the old list, so it is tried again",
          (gate.words, gate._client, len(told)), (("iris", "alexa"), None, 1))
    gate._recheck_words()
    check("but not for another 30 s", gate._rewiring.done(), True)
    await gate.cleanup()

    # The service restarting (docker compose up -d) drops every connection.
    connections: list[int] = []

    async def restarts(reader, writer):
        connections.append(1)
        while (event := await async_read_event(reader)) is not None and event.type != "audio-start":
            pass
        if len(connections) == 1:
            writer.close()
            return
        await reader.read()

    flaky = await asyncio.start_server(restarts, "127.0.0.1", 0)
    bot.WAKE_PORT = flaky.sockets[0].getsockname()[1]
    gate = bot.WakeGate(station="kitchen", on_words=told.append)
    await gate._connect()
    await asyncio.sleep(0.2)
    check("a dropped connection is noticed", gate._lost, True)
    gate._recheck_words()
    await gate._rewiring
    check("and reconnected with the same names, the display left alone",
          (len(connections), gate._lost, gate.words, len(told)), (2, False, ("iris",), 1))
    await gate.cleanup()
    flaky.close()

    # iris listed before the container has its model.
    server, port, asked = await listener(models=["okay_nabu", "alexa"])
    bot.WAKE_PORT = port
    told.clear()
    gate = bot.WakeGate(station="kitchen", on_words=told.append)
    await gate._connect()
    await asyncio.sleep(0.1)
    check("a listed name the service lacks is not asked for; alexa stands in",
          (asked, gate.words), ([["alexa"]], ("alexa",)))
    gate._words_checked = 0.0
    gate._recheck_words()
    check("and that is not taken for a change every 3 s", gate._rewiring, None)
    house._WAKE_WORDS.write_text("iris,alexa\n")
    gate._words_checked = 0.0
    gate._recheck_words()
    await gate._rewiring
    check("of a list, only the installed names", (asked[-1], gate.words, told), (["alexa"], ("alexa",), []))
    await gate.cleanup()
    server.close()

    server, port, asked = await listener(models=["alexa", "iris"])
    bot.WAKE_PORT = port
    gate = bot.WakeGate(station="kitchen", on_words=told.append)
    await gate._connect()
    await asyncio.sleep(0.1)
    check("once installed, both", (asked, gate.words), ([["iris", "alexa"]], ("iris", "alexa")))
    await gate.cleanup()
    server.close()
    house._WAKE_WORDS.write_text("iris\n")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "iris_portal"))
    import settings as portal

    portal.WAKE_WORDS = house._WAKE_WORDS
    house._WAKE_WORDS.unlink()
    portal._answer_alexa(False)
    check("the portal never switches off the only wake word",
          (house._WAKE_WORDS.exists(), house.wake_words()), (False, ("alexa",)))
    house._WAKE_WORDS.write_text("iris\n")
    portal._answer_alexa(True)
    check("switching Alexa on adds it after iris", house.wake_words(), ("iris", "alexa"))
    portal._answer_alexa(True)
    check("twice is still once", house.wake_words(), ("iris", "alexa"))
    portal._answer_alexa(False)
    check("and off removes only alexa", house.wake_words(), ("iris",))

    await tuning(tmp, portal)
    shutil.rmtree(tmp)


async def tuning(tmp: Path, portal) -> None:
    """The portal's wake sensitivity: kitchen_voice/wake_tuning.json, sent
    with each station's Detect and followed live."""
    print("\nthe wake word threshold")
    house.WAKE_TUNING = tmp / "wake_tuning.json"
    sent: list[dict] = []

    async def accept(reader, writer):
        while (event := await async_read_event(reader)) is not None:
            if Detect.is_type(event.type):
                sent.append(dict(event.data))
        writer.close()

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    bot.WAKE_PORT = server.sockets[0].getsockname()[1]
    gates = [bot.WakeGate(station=sid) for sid in ("kitchen", "bedroom")]
    for gate in gates:
        gate._own_port = gate._port = bot.WAKE_PORT
        await gate._connect()
    await asyncio.sleep(0.1)
    check("no file: each station sends its default",
          [(d["threshold"], d["trigger_level"]) for d in sent], [(0.6, 2), (0.85, 2)])

    portal._wake_tuning({"bedroom": {"threshold": 0.7, "frames": 3}})
    kitchen, bedroom = gates
    kitchen._words_checked = bedroom._words_checked = 0.0
    kitchen._recheck_words()
    check("a station whose numbers did not change keeps its connection", kitchen._rewiring, None)
    bedroom._recheck_words()
    await bedroom._rewiring
    await asyncio.sleep(0.1)
    check("the one that changed reconnects with its new numbers",
          (sent[-1]["threshold"], sent[-1]["trigger_level"], sent[-1]["names"]), (0.7, 3, list(bedroom.words)))

    portal._wake_tuning({"kitchen": {"threshold": 0.1}, "bedroom": {"threshold": 0.85, "frames": 2}})
    check("out of range is held to the limits, a default is left out of the file",
          json.loads(house.WAKE_TUNING.read_text()), {"kitchen": {"threshold": 0.3}})
    house.WAKE_TUNING.write_text("{not json")
    check("a broken file falls back to the defaults", house.wake_tuning("kitchen"), {"threshold": 0.6, "frames": 2})
    for gate in gates:
        await gate.cleanup()
    server.close()


asyncio.run(main())
print(f"\n{PASSED} passed, {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
