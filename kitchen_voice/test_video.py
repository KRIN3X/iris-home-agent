#!/usr/bin/env python3
"""A trailer on the kitchen TV, and a tool that keeps failing.

    ./.venv/bin/python test_video.py

On 2026-11-29 at 13:29 Iris was asked to find an action film for tonight and
put its trailer on the kitchen TV. She found the films, but had no way to show
a video (casting was Hermes's, which her tools told her never to ask about
devices), so she tuned channel 0, then 1, and called music_control 90 times with
actions she made up. No network and no devices: YouTube's page is made up here
Home Assistant is test_household's FakeHA, and play-on-tv a stand-in script.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import tempfile
from pathlib import Path

import devices
import test_household as house
import tools
import videos

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def claims(what: str, got, want: str) -> None:
    check(what, want.lower() in str(got).lower(), True)


def page(*items: dict) -> str:
    data = {"contents": {"sectionListRenderer": {"contents": [{"itemSectionRenderer": {"contents": list(items)}}]}}}
    return f"<html><script>var ytInitialData = {json.dumps(data)};</script></html>"


def video(vid: str, title: str, length: str | None = "2:20", channel: str = "Disney Italia") -> dict:
    renderer = {"videoId": vid, "title": {"runs": [{"text": title}]}, "ownerText": {"runs": [{"text": channel}]}}
    if length:
        renderer["lengthText"] = {"simpleText": length}
    return {"videoRenderer": renderer}


def reading_results() -> None:
    print("\nreading YouTube's results page")
    found = videos.parse(page(
        {"channelRenderer": {"channelId": "x"}},
        video("W-0Oa-2P6hY", "Zootropolis 2 | Trailer Ufficiale"),
        video("liveliveliv", "Live now", length=None),
        video("bad id", "Not a video"),
        video("hYUiwHNP1gc", "Zootropolis 2 | Trailer Finale", "2:25"),
    ))
    check("videos in order, live streams and odd ids left out",
          [v["id"] for v in found], ["W-0Oa-2P6hY", "hYUiwHNP1gc"])
    check("with title, channel and length", found[0],
          {"id": "W-0Oa-2P6hY", "title": "Zootropolis 2 | Trailer Ufficiale", "length": "2:20", "channel": "Disney Italia"})
    check("a page without results is no results", videos.parse("<html>consent</html>"), [])


def stand_in(box: Path) -> tuple[Path, Path]:
    """A play-on-tv that writes down what it was asked and exits with the
    code in the file next to it."""
    asked, code = box / "asked", box / "code"
    script = box / "play-on-tv"
    script.write_text(
        "#!/bin/sh\n"
        f'printf "%s|" "$@" >> {asked}; echo >> {asked}\n'
        f'echo "[TV] casting" >&2; exit $(cat {code} 2>/dev/null || echo 0)\n'
    )
    script.chmod(0o755)
    return script, asked


async def on_the_tv(box: Path) -> None:
    print("\nputting it on a TV")
    fake, registry = house.fresh_house(box)
    script, asked = stand_in(box)
    searched: list[str] = []

    def search(query: str) -> list[dict]:
        searched.append(query)
        return [{"id": "W-0Oa-2P6hY", "title": "Zootropolis 2 | Trailer Ufficiale", "length": "2:20", "channel": "Disney Italia"}]

    def casts() -> list[list[str]]:
        lines = asked.read_text().splitlines() if asked.exists() else []
        asked.unlink(missing_ok=True)
        return [line.rstrip("|").split("|") for line in lines]

    saved = videos.search, devices.PLAY_ON_TV, devices.SETTLE_SECONDS
    videos.search, devices.PLAY_ON_TV, devices.SETTLE_SECONDS = search, script, 0.01
    try:
        kitchen = house.hands(registry, "Grandpa")
        listed = await kitchen.list_devices()
        tvs = {d["id"]: d["can"] for d in listed["devices"] if d["id"] in devices.TVS}
        check("both TVs say they can play a video and open a web page",
              {e: {"play_video", "open_website", "tune"} <= set(can) for e, can in tvs.items()},
              {e: True for e in devices.TVS})
        lights = [d["can"] for d in listed["devices"] if d["id"] == "light.kitchen"]
        check("a light says what a light can do", lights, [["set_brightness", "toggle", "turn_off", "turn_on"]])
        described = next(s.description for s in kitchen.schemas() if s.name == "control_device")
        claims("and the device tool lists each one's abilities", described,
               "kitchen TV in the kitchen: on and off, volume and mute, play and pause, channels, "
               "a YouTube video, found by search or link, a web page")
        names = {s.name for s in kitchen.schemas()}
        check("there is one tool for devices, not one per thing they do",
              ("control_device" in names, "control_tv" in names, "play_video" in names), (True, False, False))

        out = await kitchen.control_device("tv", "play_video", what="Zootropolis 2 trailer italiano")
        check("it searches for what the model asked", searched, ["Zootropolis 2 trailer italiano"])
        check("and casts the first result to the kitchen TV", casts(),
              [["--tv", "kitchen", "https://www.youtube.com/watch?v=W-0Oa-2P6hY"]])
        check("anyone may, in the kitchen", (out.get("ok"), out.get("playing")), (True, "Zootropolis 2 | Trailer Ufficiale"))
        claims("and she is told not to read the link out", out.get("tell_them"), "never read out a link")

        fake.calls.clear()
        await kitchen.control_device("tv", "play_video", room="upstairs", what="Zootropolis 2 trailer")
        check("upstairs, the Bravia in standby is switched on, then cast to",
              ([c[:2] for c in fake.calls], casts()),
              ([("media_player", "turn_on")], [["--tv", "upstairs", "https://www.youtube.com/watch?v=W-0Oa-2P6hY"]]))

        await kitchen.control_device("tv", "play_video", what="https://youtu.be/hYUiwHNP1gc")
        check("a link is cast as it is, unsearched", (casts(), len(searched)), ([["--tv", "kitchen", "https://youtu.be/hYUiwHNP1gc"]], 2))
        await kitchen.control_device("tv", "play_video", what="--device 10.0.0.9 rm -rf")
        check("search words never reach play-on-tv's command line", casts(),
              [["--tv", "kitchen", "https://www.youtube.com/watch?v=W-0Oa-2P6hY"]])
        out = await kitchen.control_device("tv", "open_website", what="meteo.it")
        check("a web page is opened with --site", (out.get("ok"), casts()),
              (True, [["--tv", "kitchen", "--site", "https://meteo.it"]]))
        out = await kitchen.control_device("tv", "open_website", what="the weather")
        claims("words are not a web address", out.get("error"), "not a web address")
        out = await kitchen.control_device("tv", "play_video")
        claims("a video needs saying which", out.get("error"), "needs what")
        for vague in ("trailer italiano film al cinema stasera Torino", "Trailer film d'azione 2026"):
            out = await kitchen.control_device("tv", "play_video", what=vague)
            claims(f"{vague!r} is sent back to find a title first", out.get("error"), "find which one first")
        check("without searching or casting", (len(searched), casts()), (3, []))

        (box / "code").write_text("1")
        fake.calls.clear()
        out = await kitchen.control_device("tv", "play_video", what="Zootropolis 2 trailer")
        casts()
        check("when casting fails, the kitchen set opens it over ADB", (out.get("ok"), fake.calls[-1]), (True, (
            "androidtv", "adb_command",
            {"entity_id": "media_player.kitchen_tv",
             "command": "am start -a android.intent.action.VIEW -d https://www.youtube.com/watch?v=W-0Oa-2P6hY"},
        )))
        out = await kitchen.control_device("tv", "open_website", what="meteo.it")
        claims("a web page has no such fallback, and says why", out.get("error"), "would not show it ([TV] casting)")
        fake.states["media_player.kitchen_tv"] = ("unavailable", {"friendly_name": "Android TV"})
        await registry.refresh(force=True)
        fake.calls.clear()
        out = await kitchen.control_device("tv", "play_video", what="Zootropolis 2 trailer")
        claims("one switched off at the set says so", out.get("error"), "switch it on with its remote")
        check("and nothing is sent to Home Assistant", fake.calls, [])
        (box / "code").write_text("0")
        out = await kitchen.control_device("tv", "play_video", what="Zootropolis 2 trailer")
        check("but a cast that gets through anyway is done", out.get("ok"), True)
        casts()

        out = await kitchen.control_device("light", "play_video", what="Zootropolis 2 trailer")
        check("a light cannot play a video, and says what it can do",
              (out.get("error"), out.get("can_do")), ("Kitchen light cannot 'play_video'.", ["set_brightness", "toggle", "turn_off", "turn_on"]))
        stranger = house.hands(registry, None)
        out = await stranger.control_device("lamp", "turn_on", room="alex's bedroom")
        check("the room rules still come first", out.get("refused"), True)

        videos.search = lambda _q: []
        out = await kitchen.control_device("tv", "play_video", what="nothing at all")
        claims("nothing found is said plainly", out.get("error"), "nothing was found")
        check("nothing was cast", casts(), [])
    finally:
        videos.search, devices.PLAY_ON_TV, devices.SETTLE_SECONDS = saved


async def a_failing_tool(box: Path) -> None:
    print("\na tool that keeps failing is stopped")
    _, registry = house.fresh_house(box)
    kitchen = house.hands(registry, "Alex")
    calls: list = []

    async def music_control(**arguments) -> dict:
        calls.append(arguments)
        return {"error": f"Unknown action {arguments['action']!r}."}

    kitchen.music_control = music_control
    captured: dict = {}
    kitchen.register(type("LLM", (), {"register_function": lambda _s, n, h: captured.update({n: h})})())

    class Params:
        def __init__(self, **arguments) -> None:
            self.arguments = arguments
            self.results: list = []

        async def result_callback(self, result) -> None:
            self.results.append(result)

    for action in ("skip", "get_volume", "play", "load", "seek"):
        call = Params(action=action)
        await captured["music_control"](call)
    check("three failures reach the tool", len(calls), tools.FAIL_LIMIT)
    claims("then she is told to stop", call.results[0]["error"], "do not call it again")
    claims("and to try the household agent", call.results[0]["error"], "ask_hermes")
    kitchen._failures["music_control"] = [t - tools.FAIL_WINDOW - 1 for t in kitchen._failures["music_control"]]
    await captured["music_control"](Params(action="pause"))
    check("after a rest it is tried again", len(calls), tools.FAIL_LIMIT + 1)


async def main() -> int:
    box = Path(tempfile.mkdtemp(prefix="video_"))
    reading_results()
    await on_the_tv(box)
    await a_failing_tool(box)
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
