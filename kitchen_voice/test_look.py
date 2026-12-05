#!/usr/bin/env python3
"""Checks for look_here: one photo from the bedroom phone's camera stream.

    ./.venv/bin/python test_look.py

No network and no camera: the stream is a short H.264 file made here, or a
stand-in Watch, the page is a function collecting display messages, and the
vision model is a function too.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import tempfile
from dataclasses import replace
from pathlib import Path

import av
import numpy as np

import bot
import snapshots
import stations
import tools

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def hands(station, page) -> tools.KitchenTools:
    return tools.KitchenTools(
        notify=page,
        speak=lambda *_a, **_k: asyncio.sleep(0),
        working=lambda _: None,
        station=station,
    )


class StandIn:
    """A Watch that has its first frame at once, or never."""

    def __init__(self, urls, frames=True):
        self.urls = urls
        self.count = 1 if frames else 0
        self.error = "" if frames else "rtsp://127.0.0.1:8554/bedroom_eye: Connection refused"
        self.settled = __import__("threading").Event()
        self.settled.set()
        self.stopped = False

    def start(self):
        return self

    def stop(self):
        self.stopped = True

    def still(self):
        return b"\xff\xd8frame"

    def preview(self):
        return self.count, b"\xff\xd8small"


def a_video(path: Path, frames: int = 12) -> None:
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=8)
        video.width, video.height, video.pix_fmt = 320, 240, "yuv420p"
        for i in range(frames):
            picture = np.full((240, 320, 3), i * 20, dtype=np.uint8)
            for packet in video.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)


async def main() -> int:
    bedroom, kitchen = stations.station("bedroom"), stations.station("kitchen")
    print("\nwhich camera, where")
    check("the bedroom phone has a front camera; the kitchen display is not used for it",
          (bedroom.front_camera, kitchen.front_camera), (True, False))
    check("and its stream is go2rtc's restream, with the phone itself behind it",
          (bedroom.eye, bedroom.eye_direct, bedroom.eye_secret),
          ("rtsp://127.0.0.1:8554/bedroom_eye", "rtsps://iris@192.168.1.41:8554/live",
           "BEDROOM_EYE_PASSWORD"))
    names = {s.name for s in hands(bedroom, lambda **_: None).schemas()}
    check("the bedroom is offered look_here, and the kitchen camera too",
          ("look_here" in names, "look_at_kitchen" in names), (True, True))
    check("the kitchen is not offered look_here",
          "look_here" in {s.name for s in hands(kitchen, lambda **_: None).schemas()}, False)
    kitchen_look = next(s for s in hands(bedroom, lambda **_: None).schemas() if s.name == "look_at_kitchen")
    check("in the bedroom, the kitchen camera is only for the kitchen itself",
          "mean look_here" in kitchen_look.description, True)
    where = bot._where_clause(bedroom)
    check("the bedroom prompt says the phone's own camera is the one to use",
          ("use look_here" in where, "There is no camera in" in where), (True, False))
    check("the kitchen prompt says nothing of it", "look_here" in bot._where_clause(kitchen), False)

    print("\nwhere the stream is read")
    real_secret = snapshots.secret

    def secrets_file(**found):
        def read(name):
            if name not in found:
                raise SystemExit(f"{name} not found")
            return found[name]
        return read

    snapshots.secret = secrets_file(BEDROOM_EYE_PASSWORD="Pa/ss:w0rd")
    try:
        check("go2rtc first, then the phone with its password",
              snapshots.sources(bedroom),
              ["rtsp://127.0.0.1:8554/bedroom_eye", "rtsps://iris:Pa%2Fss%3Aw0rd@192.168.1.41:8554/live"])
        snapshots.secret = secrets_file(BEDROOM_EYE_PASSWORD="Pa/ss:w0rd", RELAY_PASSWORD="r3lay")
        check("with go2rtc's login, go2rtc is read with it",
              snapshots.sources(bedroom),
              ["rtsp://relay:r3lay@127.0.0.1:8554/bedroom_eye", "rtsps://iris:Pa%2Fss%3Aw0rd@192.168.1.41:8554/live"])
        check("and only go2rtc gets that login",
              (snapshots.relayed("rtsp://192.168.1.2:554/stream2"), snapshots.relayed("rtsp://127.0.0.1:8554/kitchen_sub")),
              ("rtsp://192.168.1.2:554/stream2", "rtsp://relay:r3lay@127.0.0.1:8554/kitchen_sub"))
        snapshots.secret = secrets_file()
        check("without the passwords, only go2rtc, bare", snapshots.sources(bedroom),
              ["rtsp://127.0.0.1:8554/bedroom_eye"])
    finally:
        snapshots.secret = real_secret
    check("the log never shows the login",
          snapshots.where("rtsps://iris:secret@192.168.1.41:8554/live"),
          "rtsps://192.168.1.41:8554/live")

    print("\nreading a stream")
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "eye.mp4"
        a_video(clip)
        watch = snapshots.Watch([str(Path(tmp) / "missing.mp4"), str(clip)]).start()
        check("the first source failing, the second is read",
              (watch.settled.wait(10), watch.count > 0), (True, True))
        watch._thread.join(10)
        still = watch.still()
        count, small = watch.preview()
        check("the photo is a full-size JPEG of the latest frame",
              (still[:2], av.open(__import__("io").BytesIO(still)).streams.video[0].width), (b"\xff\xd8", 320))
        check("the preview is a JPEG, numbered by frame", (small[:2], count), (b"\xff\xd8", watch.count))
        nothing = snapshots.Watch([str(Path(tmp) / "missing.mp4")]).start()
        nothing.settled.wait(10)
        check("no source at all: settled, with why, and no password in it",
              (nothing.count, "missing.mp4" in nothing.error), (0, True))

    print("\ntaking the photo")
    asked: list[tuple[bytes, str]] = []
    real_eye, real_watch = tools.ask_eye, snapshots.Watch
    tools.ask_eye = lambda image, question, *a: (asked.append((image, question)), "A tin of tomatoes.")[1]
    snapshots.COUNTDOWN = 0
    try:
        made: list[StandIn] = []
        snapshots.Watch = lambda urls: made.append(StandIn(urls)) or made[-1]
        sent: list[dict] = []
        got = await hands(bedroom, lambda **d: sent.append(d["look"])).look_here("what is this?")
        token = sent[0]["token"]
        check("the page is told to show the stream, count down, and that it is done",
              sent, [{"token": token}, {"token": token, "count": 0},
                     {"token": token, "done": True, "shot": True}])
        check("and the vision model is asked about the last frame", (got, asked[0][0]),
              ({"saw": "A tin of tomatoes."}, b"\xff\xd8frame"))
        check("with their question, and as the phone's front camera",
              ("what is this?" in asked[0][1], "front camera of an old Android phone" in asked[0][1]), (True, True))
        check("the stream is let go and the token spent",
              (made[0].stopped, snapshots.watching(token)), (True, None))

        snapshots.Watch = lambda urls: StandIn(urls, frames=False)
        sent.clear()
        got = await hands(bedroom, lambda **d: sent.append(d["look"])).look_here()
        check("a camera that does not start is said so, with why",
              ("did not start" in got.get("error", ""), "Connection refused" in got.get("error", "")),
              (True, True))
        check("and the page is told to close without a flash", sent[-1].get("shot"), False)

        got = await hands(kitchen, lambda **_: None).look_here()
        check("asked where there is no such camera, it says so", "no camera" in got.get("error", ""), True)
        got = await hands(replace(bedroom, eye="", eye_direct=""), lambda **_: None).look_here()
        check("a front camera with no stream says so", "not set up to stream" in got.get("error", ""), True)
    finally:
        tools.ask_eye, snapshots.Watch = real_eye, real_watch

    print("\nthe upstairs camera, Alex's alone")
    offered = lambda s: "look_upstairs" in {x.name for x in hands(s, lambda **_: None).schemas()}  # noqa: E731
    check("offered at his own station", offered(bedroom), True)
    check("not in the kitchen, where anyone talks", offered(kitchen), False)
    check("nor at a station of somebody else's", offered(replace(bedroom, speaker="Grandpa")), False)
    check("and no prompt names it", any("look_upstairs" in bot.system_prompt(station=s) or "upstairs camera"
                                        in bot.system_prompt(station=s) for s in (kitchen, bedroom)), False)
    grabbed: list[str] = []
    real_grab = tools.grab_frame
    tools.grab_frame = lambda url, *a: (grabbed.append(url), b"\xff\xd8up")[1]
    tools.ask_eye = lambda image, question, *a: (asked.append((image, question)), "He is asleep in bed.")[1]
    try:
        got = await hands(bedroom, lambda **_: None).look_upstairs("is he asleep?")
        check("it looks through Frigate's grandpa_room camera", (got, "grandpa_room" in grabbed[0]),
              ({"saw": "He is asleep in bed."}, True))
        got = await hands(kitchen, lambda **_: None).look_upstairs()
        check("asked anywhere else it refuses without saying there is a camera",
              (len(grabbed), "camera" in got.get("error", "x")), (1, False))
    finally:
        tools.ask_eye, tools.grab_frame = real_eye, real_grab

    print("\nthe preview")
    from fastapi.testclient import TestClient
    import server

    client = TestClient(server.app)
    check("an unknown token: nothing", client.get("/api/look/nope/live").status_code, 404)

    class OneFrame(StandIn):
        def preview(self):
            snapshots._watching.pop("t0k3n", None)  # the look ends after this frame
            return 1, b"\xff\xd8small"

    snapshots._watching["t0k3n"] = OneFrame([])
    reply = client.get("/api/look/t0k3n/live")
    check("a look in progress: MJPEG of its frames, then the end",
          (reply.status_code, reply.headers["content-type"].split(";")[0], b"\xff\xd8small" in reply.content),
          (200, "multipart/x-mixed-replace", True))
    check("nobody can post a photo any more",
          client.post("/api/look/t0k3n", content=b"\xff\xd8", headers={"Content-Type": "image/jpeg"}).status_code,
          404)

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
