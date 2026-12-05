#!/usr/bin/env python3
"""Checks for music: finding it, playing it, and keeping it off the microphone.

    ./.venv/bin/python test_music.py

No network: Home Assistant and Music Assistant are a dictionary here, and
nothing is played on the kitchen speaker.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import time
from dataclasses import replace

import devices
import music
import tools
from stations import KITCHEN

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


PLAYER = "media_player.cucina"

RESULTS = {
    "artists": [{"name": "Lucio Battisti", "uri": "spotify://artist/battisti", "media_type": "artist"}],
    "tracks": [
        {"name": "Battisti medley", "uri": "spotify://track/medley", "media_type": "track",
         "artists": [{"name": "Cover Band"}]},
        {"name": "Emozioni", "uri": "spotify://track/emozioni", "media_type": "track",
         "artists": [{"name": "Lucio Battisti"}]},
    ],
    "albums": [], "playlists": [], "radio": [],
}


class FakeHA:
    def __init__(self, state: str = "idle", volume: float = 0.4, results: dict | None = None) -> None:
        self.state = state
        self.volume = volume
        self.results = RESULTS if results is None else results
        self.calls: list[tuple[str, str, dict]] = []
        self.slow = 0.0

    async def get(self, path: str, timeout: float = 10):
        if path.startswith("config/config_entries"):
            return [{"entry_id": "ENTRY", "state": "loaded"}]
        await asyncio.sleep(self.slow)
        return {
            "entity_id": PLAYER,
            "state": self.state,
            "attributes": {"volume_level": self.volume, "media_title": "Emozioni", "media_artist": "Lucio Battisti"},
        }

    async def call(self, domain: str, service: str, data: dict | None = None, *, response: bool = False, timeout: float = 15):
        self.calls.append((domain, service, data or {}))
        if service == "search":
            return {"service_response": self.results}
        if service == "media_pause":
            self.state = "paused"
        elif service in ("media_play", "play_media"):
            self.state = "playing"
        elif service == "media_stop":
            self.state = "idle"
        elif service == "volume_set":
            self.volume = data["volume_level"]
        return None

    def services(self) -> list[str]:
        return [s for _, s, _ in self.calls if s != "search"]


def fresh(ha: FakeHA) -> music.Music:
    music.ha_get, music.ha_call = ha.get, ha.call
    music._entry["id"] = None
    return music.Music(PLAYER)


def picking() -> None:
    print("picking what was meant")
    check("no kind: the artist, not a song with the name in it",
          music.best(RESULTS, "Lucio Battisti", None)["uri"], "spotify://artist/battisti")
    check("a song: the exact title, not the first result",
          music.best(RESULTS, "emozioni", "track")["uri"], "spotify://track/emozioni")
    check("accents and case do not matter",
          music.best({"radio": [{"name": "Radio Città", "uri": "r1"}]}, "radio citta", None)["uri"], "r1")
    check("a kind with no exact match: its first result",
          music.best(RESULTS, "something else", "track")["uri"], "spotify://track/medley")
    check("the kind is filled in when the result lacks it",
          music.best({"radio": [{"name": "Radio Italia", "uri": "r"}]}, "Radio Italia", "radio")["media_type"], "radio")
    check("nothing found", music.best({"artists": [], "tracks": []}, "zzz", None), None)
    queen = {
        "artists": [{"name": "Bohemian Rhapsody", "uri": "a/band"}, {"name": "Queen", "uri": "a/queen"}],
        "albums": [{"name": "Bohemian Rhapsody", "uri": "al/cover", "artists": [{"name": "Angelina Jordan"}]}],
        "tracks": [{"name": "Bohemian Rhapsody", "uri": "t/queen", "artists": [{"name": "Queen"}]}],
    }
    check("a song title that a band also took: the song", music.best(queen, "Bohemian Rhapsody", None)["uri"], "t/queen")
    check("asked as an artist: the band after all", music.best(queen, "Bohemian Rhapsody", "artist")["uri"], "a/band")
    check("a song is said with its artist", music.describe(RESULTS["tracks"][1]), "Emozioni by Lucio Battisti")
    check("an artist is just the name", music.describe(RESULTS["artists"][0]), "Lucio Battisti")


async def around_conversations() -> None:
    print("paused while Iris listens")
    ha = FakeHA(state="playing", volume=0.4)
    speaker = fresh(ha)
    await speaker.hold()
    check("waking pauses what is playing, and puts her volume back", ha.services(), ["media_pause", "volume_set"])
    check("at her level", ha.volume, music.VOICE_VOLUME)
    await speaker.carry_on()
    check("sleeping carries on with it, at the music's level",
          (ha.services()[2:], ha.volume), (["volume_set", "media_play"], 0.4))

    ha = FakeHA(state="idle")
    speaker = fresh(ha)
    await speaker.hold()
    await speaker.carry_on()
    check("nothing playing: nothing paused, nothing started", ha.services(), [])

    ha = FakeHA(state="paused")
    speaker = fresh(ha)
    await speaker.hold()
    await speaker.carry_on()
    check("paused by somebody: still paused after the conversation", ha.services(), [])

    ha = FakeHA(state="playing")
    ha.slow = 0.05
    speaker = fresh(ha)
    await asyncio.gather(speaker.hold(), speaker.carry_on())
    check("a wake and a sleep at once still end playing", ha.state, "playing")

    print("one volume, two levels")
    ha = FakeHA(state="playing", volume=0.3)
    speaker = fresh(ha)
    await speaker.hold()
    await speaker.carry_on()
    ha.state = "idle"
    await speaker.hold()
    check("music that stopped by itself still gives her level back", ha.volume, music.VOICE_VOLUME)
    ha.volume = 0.6
    speaker.queue(RESULTS["artists"][0])
    await speaker.carry_on()
    check("the buttons pressed while it is quiet set her level", speaker.voice_volume, 0.6)
    check("and the music comes in at its own", ha.volume, 0.3)
    ha.volume = 0.15
    await speaker.hold()
    check("the buttons pressed during music set the music's level", speaker.music_volume, 0.15)
    check("and she speaks at hers", ha.volume, 0.6)
    await speaker.carry_on()
    check("which the music keeps", ha.volume, 0.15)

    ha = FakeHA(state="idle", volume=0.52)
    speaker = fresh(ha)
    await speaker.hold()
    check("no music anywhere: her volume is left alone", ha.services(), [])


async def asked_for() -> None:
    print("asked for in a conversation")
    ha = FakeHA(state="playing")
    speaker = fresh(ha)
    await speaker.hold()
    item = await speaker.find("Emozioni", "track", "Lucio Battisti")
    search = next(d for _, s, d in ha.calls if s == "search")
    check("the search goes to the integration's entry", search["config_entry_id"], "ENTRY")
    check("with the kind and artist given", (search["media_type"], search["artist"]), (["track"], "Lucio Battisti"))
    speaker.queue(item)
    check("nothing starts while Iris is still listening", ha.services(), ["media_pause", "volume_set"])
    await speaker.carry_on()
    play = next(d for _, s, d in ha.calls if s == "play_media")
    check("it starts when the conversation ends, replacing what was on",
          (play["media_id"], play["media_type"], play["enqueue"]), ("spotify://track/emozioni", "track", "replace"))
    check("a single song carries on with music like it", play["radio_mode"], True)
    check("and the old music is not resumed on top", ha.services()[2:], ["volume_set", "play_media"])

    ha = FakeHA(volume=0.52)
    speaker = fresh(ha)
    speaker.queue(item)
    await speaker.carry_on()
    check("the first music of the day starts quietly", ha.volume, music.MUSIC_VOLUME)

    ha = FakeHA()
    speaker = fresh(ha)
    speaker.queue(music.best(RESULTS, "Lucio Battisti", "artist"))
    await speaker.carry_on()
    play = next(d for _, s, d in ha.calls if s == "play_media")
    check("an artist plays without radio mode", play["radio_mode"], False)

    ha = FakeHA(state="unavailable")
    check("a speaker that is not connected says so",
          await fresh(ha).ready(), "the speaker here is not connected to Music Assistant")
    check("a connected one is ready", await fresh(FakeHA()).ready(), None)


async def controls() -> None:
    print("controls during a conversation")
    ha = FakeHA(state="playing")
    speaker = fresh(ha)
    await speaker.hold()
    check("what is playing, while it is paused for her",
          await speaker.control("what_is_playing"), {"playing": True, "title": "Emozioni", "artist": "Lucio Battisti"})
    check("pause", await speaker.control("pause"), {"ok": True, "music": "paused"})
    await speaker.carry_on()
    check("paused on request: not resumed when the conversation ends", ha.state, "paused")

    check("resume waits for the reply", (await speaker.control("resume"))["starts"], "when you have finished speaking")
    check("and has not started yet", ha.state, "paused")
    await speaker.carry_on()
    check("then it plays", ha.state, "playing")

    await speaker.hold()
    await speaker.control("next")
    check("next waits too", ha.services()[-1], "volume_set")
    await speaker.carry_on()
    check("then skips and plays", ha.services()[-2:], ["media_next_track", "media_play"])

    ha = FakeHA(state="playing", volume=0.4)
    speaker = fresh(ha)
    await speaker.hold()
    check("louder: the music's level", await speaker.control("louder"), {"ok": True, "music_volume_percent": 50})
    check("not her voice, mid-conversation", ha.volume, music.VOICE_VOLUME)
    await speaker.carry_on()
    check("heard when the music is", ha.volume, 0.5)
    check("while it plays, at once", (await speaker.control("quieter"), ha.volume), ({"ok": True, "music_volume_percent": 40}, 0.4))
    speaker.music_volume = 0.1
    check("quieter never goes silent", await speaker.control("quieter"), {"ok": True, "music_volume_percent": 5})
    check("set_volume", await speaker.control("set_volume", 30), {"ok": True, "music_volume_percent": 30})
    check("set_volume needs a value", "error" in await speaker.control("set_volume"), True)
    check("stop", await speaker.control("stop"), {"ok": True, "music": "stopped"})
    check("what is playing, with nothing on", await speaker.control("what_is_playing"), {"playing": False})
    check("resume with nothing to resume", "error" in await speaker.control("resume"), True)


async def the_tools() -> None:
    print("the tools")
    ha = FakeHA()
    music.ha_get, music.ha_call = ha.get, ha.call
    music._entry["id"] = None
    music._players.clear()
    closed: list[bool] = []

    def hands(station):
        return tools.KitchenTools(
            notify=lambda **_: None, speak=None, working=lambda _: None,
            station=station, close=lambda: closed.append(True),
        )

    names = [s.name for s in hands(KITCHEN).schemas()]
    check("the kitchen has both music tools", ("play_music" in names, "music_control" in names), (True, True))
    names = [s.name for s in hands(replace(KITCHEN, id="bedroom", player="")).schemas()]
    check("a station with no speaker has neither", ("play_music" in names, "music_control" in names), (False, False))

    kitchen = hands(KITCHEN)
    got = await kitchen.play_music("Lucio Battisti")
    check("play_music says what it found", got["found"], "Lucio Battisti")
    check("and closes the conversation after the reply", closed, [True])
    check("nothing has played yet", ha.services(), [])
    await kitchen.music.carry_on()
    check("it plays once the conversation is over", ha.services(), ["volume_set", "play_media"])

    closed.clear()
    ha.results = {"artists": [], "tracks": []}
    got = await kitchen.play_music("zzz")
    check("nothing found: an error, and the conversation stays open", ("error" in got, closed), (True, []))

    ha.state = "playing"
    await kitchen.music_control("louder")
    check("volume does not close the conversation", closed, [])
    await kitchen.music_control("next")
    check("next does", closed, [True])

    ha.state = "unavailable"
    got = await kitchen.play_music("Lucio Battisti")
    check("the speaker app not running: said, not attempted", "not connected" in got.get("error", ""), True)


async def waiting_for_the_reply() -> None:
    print("waiting for the reply to be said")
    began = time.monotonic()

    def speaking() -> bool:
        t = time.monotonic() - began
        return 0.2 < t < 0.5 or 0.8 < t < 1.1

    await music.wait_for_reply(speaking, settle=0.5)
    took = time.monotonic() - began
    check("a gap between two sentences is not the end", 1.5 <= took < 1.9, True)

    began = time.monotonic()
    await music.wait_for_reply(lambda: False, start=0.3, settle=0.2)
    check("a reply that never comes does not hold the music forever", time.monotonic() - began < 0.8, True)


async def now_playing() -> None:
    print("the display's now-playing bar")
    ha = FakeHA(state="idle", volume=0.3)
    speaker = fresh(ha)
    check("nothing on: no bar", await speaker.now_playing(), None)
    ha.state = "playing"
    check("playing: what, who by, and the volume",
          await speaker.now_playing(), {"playing": True, "title": "Emozioni", "by": "Lucio Battisti", "volume": 30})
    await speaker.hold()
    check("paused while Iris listens: still there, at the music's level",
          await speaker.now_playing(), {"playing": False, "title": "Emozioni", "by": "Lucio Battisti", "volume": 30})
    await speaker.carry_on()
    speaker.changed.clear()
    await speaker.control("pause")
    check("pausing tells the bar at once", speaker.changed.is_set(), True)
    check("paused by hand: shown, to be started again", (await speaker.now_playing())["playing"], False)
    speaker._paused_at -= music.PAUSED_SHOWN + 1
    check("but not for ever", await speaker.now_playing(), None)
    await speaker.resume_now()
    check("its play button carries on at the music's level", (ha.state, ha.volume), ("playing", 0.3))
    check("and it is back", (await speaker.now_playing())["playing"], True)
    await speaker.step_volume(1)
    check("+ turns the music up a step, heard at once", (ha.volume, (await speaker.now_playing())["volume"]), (0.4, 40))
    await speaker.hold()
    await speaker.step_volume(-1)
    check("− while Iris listens: the music's level, not hers", (ha.volume, speaker.music_volume), (music.VOICE_VOLUME, 0.3))
    await speaker.carry_on()
    check("and is heard when it carries on", ha.volume, 0.3)
    for _ in range(10):
        await speaker.step_volume(-1)
    check("never down to silence", ha.volume, music.FLOOR)
    ha.state = "idle"
    check("stopped: the bar goes", await speaker.now_playing(), None)


async def failing() -> None:
    print("music that was promised and did not come is said")
    told: list = []

    async def on_failed(why: str) -> None:
        told.append(why)

    # 2026-10-31 17:44: Music Assistant could not reach Spotify.
    ha = FakeHA(state="idle")
    real_call = ha.call

    async def no_spotify(domain, service, data=None, **kw):
        if service == "play_media":
            ha.calls.append((domain, service, data or {}))
            raise RuntimeError("HTTP Error 500: Internal Server Error")
        return await real_call(domain, service, data, **kw)

    saved_retry, music.START_RETRY = music.START_RETRY, 0.05
    music.ha_call = ha.call = no_spotify
    speaker = fresh(ha)
    music.ha_call = no_spotify
    speaker.on_failed = on_failed
    speaker.queue({"name": "jazz etc..", "uri": "spotify://playlist/jazz", "media_type": "playlist"})
    await speaker.carry_on()
    check("asked for and not started: she is told why", told, ["HTTP Error 500: Internal Server Error"])
    check("after trying three times", sum(c[1] == "play_media" for c in ha.calls), music.START_TRIES)

    told.clear()
    ha = FakeHA(state="idle")
    blips: list = []

    async def one_blip(domain, service, data=None, **kw):
        if service == "play_media" and not blips:
            blips.append(service)
            raise RuntimeError("HTTP Error 500: Internal Server Error")
        return await FakeHA.call(ha, domain, service, data, **kw)

    speaker = fresh(ha)
    music.ha_call = one_blip
    speaker.on_failed = on_failed
    speaker.queue({"name": "jazz etc..", "uri": "spotify://playlist/jazz", "media_type": "playlist"})
    await speaker.carry_on()
    check("one blip: tried again, playing, nothing said", (told, ha.state), ([], "playing"))

    told.clear()
    ha = FakeHA(state="paused")
    fails: list = []

    async def play_blips(domain, service, data=None, **kw):
        if service == "media_play" and not fails:
            fails.append(service)
            raise RuntimeError("HTTP Error 500: Internal Server Error")
        return await FakeHA.call(ha, domain, service, data, **kw)

    speaker = fresh(ha)
    music.ha_call = play_blips
    speaker.on_failed = on_failed
    await speaker.control("next")
    await speaker.carry_on()
    skips = sum(c[1] == "media_next_track" for c in ha.calls)
    check("a skip is not repeated when only the play is retried", (skips, ha.state, told), (1, "playing", []))

    told.clear()
    ha = FakeHA(state="playing")
    speaker = fresh(ha)
    speaker.on_failed = on_failed
    await speaker.hold()
    music.ha_call = no_spotify
    ha.state = "idle"
    await speaker.carry_on()
    check("paused only by the conversation: nothing promised, nothing said", told, [])

    told.clear()
    ha = FakeHA(state="idle")

    async def never_plays(domain, service, data=None, **kw):
        ha.calls.append((domain, service, data or {}))
        return None

    speaker = fresh(ha)
    music.ha_call = never_plays
    speaker.on_failed = on_failed
    saved, music.START_WAIT = music.START_WAIT, 0.6
    try:
        speaker.queue({"name": "jazz etc..", "uri": "spotify://playlist/jazz", "media_type": "playlist"})
        await speaker.carry_on()
    finally:
        music.START_WAIT = saved
    check("accepted but never playing counts as not started", len(told), 1)

    told.clear()
    ha = FakeHA(state="idle")
    speaker = fresh(ha)
    speaker.on_failed = on_failed
    speaker.queue({"name": "jazz etc..", "uri": "spotify://playlist/jazz", "media_type": "playlist"})
    await speaker.carry_on()
    check("and music that starts says nothing", (told, ha.state), ([], "playing"))
    music.START_RETRY = saved_retry


def registry() -> None:
    print("the device tools leave the players alone")
    check("Music Assistant's players are skipped", "integration_entities('music_assistant')" in devices._REGISTRY_TEMPLATE, True)


async def main() -> int:
    picking()
    await around_conversations()
    await asked_for()
    await controls()
    await the_tools()
    await waiting_for_the_reply()
    await now_playing()
    await failing()
    registry()
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
