#!/usr/bin/env python3
"""Keeping each station's display connected, and saying so when it is not.

The display is the assistant's only ear. On 2026-10-17 the kitchen's dropped
off at 10:47 and stayed off until 13:54: the page's own reconnect loop never
fired, the service reported itself healthy throughout, and nobody knew until
they spoke to it. Three hours of a deaf kitchen with an elderly man in it.

So this watches from the server side, where the outage is visible:

1. After a few minutes disconnected, it nudges the device over ADB: wake the
   screen, then reload the page through the browser's DevTools socket. If no
   page is open, it opens the station's page URL when one is configured, or
   relaunches the browser, which restores its last tab.
2. If that has not brought it back after a while, Alex gets one
   WhatsApp message saying so — and another when it is back.

One watch per station (`stations.yaml`), living for the whole process rather
than a session: a session is exactly the thing that does not exist while the
display is gone.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from loguru import logger

import config
import outbox
from stations import Station

ADB = Path(os.environ.get("KITCHEN_ADB", config.path("adb") or "adb"))
# Local ports for the DevTools forward; one per station so two recoveries at
# once cannot reload each other's page.
DEVTOOLS_PORT = int(os.environ.get("KITCHEN_DISPLAY_DEVTOOLS_PORT", "9223"))

RECOVER_AFTER = float(os.environ.get("KITCHEN_DISPLAY_RECOVER_AFTER", "180"))
RECOVER_EVERY = float(os.environ.get("KITCHEN_DISPLAY_RECOVER_EVERY", "600"))
ALERT_AFTER = float(os.environ.get("KITCHEN_DISPLAY_ALERT_AFTER", "900"))
CHECK_SECONDS = 30.0
VOLUME_EVERY = float(os.environ.get("KITCHEN_DISPLAY_VOLUME_EVERY", "300"))


async def _run(*args: str, timeout: float = 15) -> tuple[int, str]:
    process = await asyncio.create_subprocess_exec(
        str(ADB), *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(), timeout)
    except asyncio.TimeoutError:
        process.kill()
        return 1, "timed out"
    return process.returncode or 0, out.decode(errors="replace").strip()


def _reload_over_devtools(port: int) -> str | None:
    """Reload the open page. Returns its URL, or None if there was no page."""
    import websockets.sync.client as ws_client

    pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5))
    page = next((p for p in pages if p.get("type") == "page" and p.get("url", "").startswith("http")), None)
    if not page:
        return None
    with ws_client.connect(page["webSocketDebuggerUrl"], max_size=None, open_timeout=5) as ws:
        ws.send(json.dumps({"id": 1, "method": "Page.reload", "params": {"ignoreCache": True}}))
        ws.recv(timeout=5)
    return page["url"]


async def recover(station: Station, port: int = DEVTOOLS_PORT) -> str:
    """One attempt at bringing a station's display back. Returns what was done."""
    if not ADB.exists():
        return "no adb"
    if not station.adb:
        return "no ADB address configured"
    # Network ADB, so it has to be (re)connected before `-s` can address it.
    _, said = await _run("connect", station.adb)
    if "connected" not in said:
        return f"{station.device} is not reachable over ADB ({said[:80]})"

    async def adb(*args: str) -> tuple[int, str]:
        return await _run("-s", station.adb, *args)

    await adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    code = 1
    socket = station.devtools
    if socket == "webview":
        # An app's WebView names its socket after the process, so it changes
        # every time the app starts.
        _, pid = await adb("shell", "pidof", station.browser)
        socket = f"webview_devtools_remote_{pid.split()[0]}" if pid.strip().isdigit() else ""
    if socket:
        code, _ = await adb("forward", f"tcp:{port}", f"localabstract:{socket}")
    try:
        if code == 0:
            try:
                if await asyncio.to_thread(_reload_over_devtools, port):
                    return "reloaded the page"
            except Exception as err:  # noqa: BLE001
                logger.info(f"display {station.id}: DevTools reload failed ({err}); restarting the browser")
        # The station app keeps its own page address, and answers no VIEW intent.
        if station.url and station.browser and station.devtools != "webview":
            await adb("shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", station.url, station.browser)
            return "opened the page"
        if not station.browser:
            return "woke the screen"
        await adb("shell", "am", "force-stop", station.browser)
        await asyncio.sleep(2)
        await adb("shell", "monkey", "-p", station.browser, "-c", "android.intent.category.LAUNCHER", "1")
        return "restarted the browser"
    finally:
        if code == 0:
            await adb("forward", "--remove", f"tcp:{port}")


def speaker_volume(dumpsys: str) -> int | None:
    """The media volume on the built-in speaker, from `dumpsys audio`."""
    block = dumpsys.split("- STREAM_MUSIC:", 1)[1:]
    if not block:
        return None
    block = block[0].split("\n- STREAM_", 1)[0]
    if re.search(r"Muted: true", block):
        return 0
    found = re.search(r"\(speaker\): (\d+)", block)
    return int(found.group(1)) if found else None


async def keep_audible(station: Station) -> str | None:
    """Put the speaker back to `restore_volume` when it is at 0. Returns what
    was found and done, or None when there was nothing to do."""
    if not station.restore_volume or not station.adb or not ADB.exists():
        return None
    _, said = await _run("connect", station.adb)
    if "connected" not in said:
        return None
    _, dump = await _run("-s", station.adb, "shell", "dumpsys", "audio")
    if speaker_volume(dump) != 0:
        return None
    await _run("-s", station.adb, "shell", "cmd", "media_session", "volume",
               "--stream", "3", "--set", str(station.restore_volume))
    _, dump = await _run("-s", station.adb, "shell", "dumpsys", "audio")
    now = speaker_volume(dump)
    if now:
        return f"its speaker volume was at 0, so nobody could hear the assistant; put it back to {now} of 15"
    return "its speaker volume is at 0, so nobody can hear the assistant, and it could not be raised over ADB"


class DisplayWatch:
    def __init__(self, station: Station, port: int = DEVTOOLS_PORT) -> None:
        self.station = station
        self._port = port
        self._connected = False
        self._since = time.monotonic()
        self._since_clock = datetime.now()
        self._last_attempt = 0.0
        self._attempts: list[str] = []
        self._alerted = False
        self._volume_at = 0.0
        self._quiet_told = False
        self._task: asyncio.Task | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def watching(self) -> bool:
        return self._task is not None

    def start(self) -> None:
        if not self._task:
            self._task = asyncio.create_task(self._watch())

    def up(self) -> None:
        was_alerted = self._alerted
        self._connected = True
        self._attempts.clear()
        self._alerted = False
        if was_alerted:
            down = (time.monotonic() - self._since) / 60
            asyncio.create_task(
                outbox.tell_owner(
                    f"{self.station.label}: the display is back online after {down:.0f} minutes."
                )
            )

    def down(self) -> None:
        if self._connected:
            self._since = time.monotonic()
            self._since_clock = datetime.now()
        self._connected = False

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(CHECK_SECONDS)
            try:
                await self._check()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.warning(f"display watch ({self.station.id}): {err}")

    async def _check(self) -> None:
        if self._connected:
            if time.monotonic() - self._volume_at >= VOLUME_EVERY:
                self._volume_at = time.monotonic()
                done = await keep_audible(self.station)
                if done and not (self._quiet_told and "could not" in done):
                    logger.warning(f"{self.station.id} display: {done}")
                    await outbox.tell_owner(f"{self.station.label}: the display ({self.station.device}): {done}.")
                self._quiet_told = bool(done and "could not" in done)
            return
        away = time.monotonic() - self._since
        now = time.monotonic()
        if away >= RECOVER_AFTER and now - self._last_attempt >= RECOVER_EVERY:
            self._last_attempt = now
            done = await recover(self.station, self._port)
            self._attempts.append(done)
            logger.warning(f"{self.station.id} display offline for {away / 60:.0f} min; {done}")
        if away >= ALERT_AFTER and not self._alerted:
            self._alerted = True
            tried = "; ".join(self._attempts) or "nothing could be tried"
            await outbox.tell_owner(
                f"{self.station.label}: the display ({self.station.device}) has been offline "
                f"since {self._since_clock:%H:%M}, so the assistant cannot hear anyone there. "
                f"Tried: {tried}. It may need a look (power, Wi-Fi, or the browser)."
            )


_watches: dict[str, DisplayWatch] = {}


def display_watch(station: Station) -> DisplayWatch:
    watch = _watches.get(station.id)
    if watch is None:
        watch = _watches[station.id] = DisplayWatch(station, DEVTOOLS_PORT + len(_watches))
    else:
        watch.station = station
    return watch
