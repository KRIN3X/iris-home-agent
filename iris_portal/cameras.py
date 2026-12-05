"""Live views for the Cameras drawer: the kitchen Tapo and each station's own camera.

Every view is read from go2rtc's restream on this host only while a tile is
open, and decoded here into small JPEGs by the reader behind look_here
(kitchen_voice/snapshots.py). The bedroom phone runs its camera only while
its stream is read, so an open tile keeps it on: views stop by themselves
after VIEW_LIMIT, and the page closes them with the drawer.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from pathlib import Path

from loguru import logger

import config
import house
import snapshots
from stations import all_stations

KITCHEN = f"rtsp://{config.service('rtsp_relay')}/{config.camera('kitchen_stream')}"
VIEW_LIMIT = 10 * 60
MAX_VIEWS = 4
EVERY = 0.1
WIDTH = 960

# Station cameras Frigate can record, by station id. While Frigate records the
# bedroom it reads the phone's stream all day, and the phone's encoder alone
# ran it flat on its charger (2026-11-08), so recording is a switch, off
# unless turned on. Frigate keeps the camera enabled in its config (a camera
# disabled there cannot be turned on at runtime) and is told over MQTT.
RECORDED = {"bedroom": "bedroom"}
FRIGATE = config.service("frigate")
WANTED = Path(__file__).resolve().parent / "recording.json"
REASSERT = 60

_open: set[snapshots.Watch] = set()
_errors: dict[str, str] = {}


def _wanted() -> dict[str, bool]:
    try:
        raw = json.loads(WANTED.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        raw = {}
    return {cid: raw.get(cid) is True for cid in RECORDED}


def _frigate_enabled() -> dict[str, bool]:
    config = json.loads(urllib.request.urlopen(f"{FRIGATE}/api/config", timeout=5).read())
    return {cid: bool(config["cameras"][cam]["enabled"])
            for cid, cam in RECORDED.items() if cam in config["cameras"]}


async def _tell_frigate(cid: str, on: bool) -> None:
    await house.ha_call("mqtt", "publish", {
        "topic": f"frigate/{RECORDED[cid]}/enabled/set", "payload": "ON" if on else "OFF"})


async def recording() -> dict[str, bool | None]:
    """Whether Frigate is recording each camera that has a switch; None if
    Frigate cannot be asked."""
    try:
        return await asyncio.to_thread(_frigate_enabled)
    except Exception:  # noqa: BLE001
        return {cid: None for cid in RECORDED}


async def set_recording(cid: str, on: bool) -> bool | None:
    """Turn a camera's recording on or off, and what Frigate then reports."""
    wanted = _wanted() | {cid: on}
    tmp = WANTED.with_suffix(".tmp")
    tmp.write_text(json.dumps(wanted, indent=2) + "\n")
    tmp.replace(WANTED)
    await _tell_frigate(cid, on)
    logger.info(f"cameras: recording {cid} turned {'on' if on else 'off'}")
    for _ in range(20):
        await asyncio.sleep(0.25)
        if (await recording()).get(cid) == on:
            break
    return (await recording()).get(cid)


async def keep_recording_as_set() -> None:
    """Frigate comes back from a restart recording everything in its config,
    so the switches are put back as they were left."""
    while True:
        wanted, actual = _wanted(), await recording()
        for cid, on in wanted.items():
            if actual.get(cid) is not None and actual[cid] != on:
                logger.info(f"cameras: Frigate had {cid} recording {'off' if on else 'on'}; "
                            f"putting it back {'on' if on else 'off'}")
                try:
                    await _tell_frigate(cid, on)
                except Exception as err:  # noqa: BLE001
                    logger.warning(f"cameras: could not reach Frigate's switch for {cid}: {err}")
        await asyncio.sleep(REASSERT)


def _stations():
    return {sid: st for sid, st in all_stations().items() if st.front_camera and st.eye}


async def listing() -> list[dict]:
    found = [{"id": "kitchen", "name": "Kitchen", "sub": " · ".join(p for p in (config.camera("kitchen_model"), config.camera("kitchen_stream")) if p),
              "wakes": False, "error": _errors.get("kitchen", "")}]
    recorded = await recording()
    for sid, st in _stations().items():
        found.append({"id": sid, "name": st.name[:1].upper() + st.name[1:],
                      "sub": f"front camera of {st.device} · {snapshots.where(st.eye).rsplit('/', 1)[-1]}",
                      "wakes": True, "error": _errors.get(sid, ""),
                      "switch": sid in recorded, "recording": recorded.get(sid)})
    return found


def sources(cid: str) -> list[str] | None:
    if cid == "kitchen":
        return [snapshots.relayed(KITCHEN)]
    st = _stations().get(cid)
    return snapshots.sources(st) if st else None


def busy() -> bool:
    return len(_open) >= MAX_VIEWS


async def frames(cid: str, urls: list[str]):
    """Multipart JPEG parts until the view is closed, fails or runs out."""
    watch = snapshots.Watch(urls, label=f"portal camera {cid}").start()
    _open.add(watch)
    shown, until = 0, time.monotonic() + VIEW_LIMIT
    try:
        while time.monotonic() < until:
            if watch.settled.is_set() and not watch.count:
                _errors[cid] = watch.error
                return
            count, jpeg = await asyncio.to_thread(watch.preview, WIDTH)
            if count == shown and not watch.alive():
                _errors[cid] = "the stream ended"
                return
            if count != shown:
                if shown == 0:
                    _errors.pop(cid, None)
                shown = count
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            await asyncio.sleep(EVERY)
    finally:
        watch.stop()
        _open.discard(watch)
