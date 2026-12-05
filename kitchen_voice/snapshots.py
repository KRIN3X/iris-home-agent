"""Photos for `look_here`, taken from the station's camera stream.

The bedroom phone streams its front camera from a background app (Android IP
Camera, a foreground service), and go2rtc in the Frigate container re-serves
it as rtsp://127.0.0.1:8554/bedroom_eye, the way it re-serves the kitchen
Tapo. The page never opens the camera itself: Android gives a camera to one
app at a time, so the page taking it would cut the stream.

When somebody asks Iris to look, a Watch opens the stream and decodes it, the
page shows it (`api/look/<token>/live`) while it counts down, and the last
frame is the photo. The token is good only while that look lasts. Nothing is
written to disk: the photo goes to the vision model and is dropped.
"""

from __future__ import annotations

import io
import secrets
import threading
from urllib.parse import quote, urlsplit, urlunsplit

import av
from loguru import logger

import config
from house import secret

# Seconds of preview before the photo, so they can hold the thing up.
COUNTDOWN = 3
# The phone only runs its camera while the stream is being read, and starting
# it took 6-7 s on 2026-11-06. TOOL_PATIENCE (bot.py, 30 s) has to cover this,
# the countdown and the vision model.
WAKE = 15
PREVIEW_WIDTH = 640
# go2rtc's restream, and the login Frigate gives it (go2rtc.rtsp in
# frigate/config/config.yml). Without the secret the address goes out bare.
RELAY = config.service("rtsp_relay")
RELAY_USER = "relay"
RELAY_SECRET = "RELAY_PASSWORD"


def relayed(url: str) -> str:
    """The address with go2rtc's login when it points at the restream."""
    parts = urlsplit(url)
    if parts.netloc != RELAY:
        return url
    try:
        password = secret(RELAY_SECRET)
    except SystemExit:
        return url
    return _with_password(urlunsplit(parts._replace(netloc=f"{RELAY_USER}@{RELAY}")), password)


def sources(station) -> list[str]:
    """Where to read the station's camera: go2rtc first, then the phone itself.

    go2rtc only has the stream while it was added through its API or from
    Frigate's config, and an API-added one is gone after a Frigate restart.
    """
    found = [relayed(station.eye)] if station.eye else []
    if station.eye_direct:
        try:
            password = secret(station.eye_secret) if station.eye_secret else ""
        except SystemExit:
            logger.warning(f"look_here: {station.eye_secret} is not in the secrets file")
        else:
            found.append(_with_password(station.eye_direct, password))
    return found


def _with_password(url: str, password: str) -> str:
    if not password:
        return url
    parts = urlsplit(url)
    user, host = parts.netloc.rsplit("@", 1) if "@" in parts.netloc else ("", parts.netloc)
    return urlunsplit(parts._replace(netloc=f"{user}:{quote(password, safe='')}@{host}"))


def where(url: str) -> str:
    """A source for the log, without its login."""
    parts = urlsplit(url)
    if not parts.netloc:
        return url
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname}{port}{parts.path}"


def _jpeg(image, quality: int) -> bytes:
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality)
    return out.getvalue()


class Watch:
    """One stream, decoded in a thread for as long as a look lasts."""

    def __init__(self, urls: list[str], label: str = "look_here"):
        self._urls = urls
        self._label = label
        self._stop = threading.Event()
        self.settled = threading.Event()  # the first frame, or every source failed
        self.error = ""
        self.count = 0
        self._frame = None
        self._preview: tuple[int, bytes] = (0, b"")
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name=label, daemon=True)

    def start(self) -> Watch:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        errors = []
        for url in self._urls:
            if self._stop.is_set():
                break
            try:
                self._read(url)
            except Exception as err:  # noqa: BLE001
                # FFmpeg's message carries the address, password and all.
                why = getattr(err, "strerror", None) or type(err).__name__
                errors.append(f"{where(url)}: {why}")
                logger.warning(f"{self._label}: no picture from {where(url)} ({why})")
            if self.count:
                break
        if not self.count:
            self.error = "; ".join(errors) or "no picture"
        self.settled.set()

    def _read(self, url: str) -> None:
        # FFmpeg's default 5 s of probing doubled the wait for the first
        # frame (2.4 s cold with this, 5.4 s without, 2026-11-06). Frame
        # threading is left off for the same reason: it holds frames back.
        options = {
            "rtsp_transport": "tcp", "timeout": str(WAKE * 1_000_000),
            "analyzeduration": "500000", "probesize": "200000",
        }
        with av.open(url, options=options, timeout=(WAKE, 5)) as container:
            video = container.streams.video[0]
            for frame in container.decode(video):
                with self._lock:
                    self._frame = frame
                    self.count += 1
                if self.count == 1:
                    logger.info(f"{self._label}: watching {where(url)}, {frame.width}x{frame.height}")
                    self.settled.set()
                if self._stop.is_set():
                    return

    def still(self) -> bytes:
        """The latest frame at full size: the photo."""
        with self._lock:
            frame = self._frame
        if frame is None:
            raise RuntimeError(self.error or "no picture")
        return _jpeg(frame.to_image(), 90)

    def preview(self, width: int = PREVIEW_WIDTH) -> tuple[int, bytes]:
        """The latest frame, small, and which one it is (0 before the first)."""
        with self._lock:
            frame, count = self._frame, self.count
        if frame is None:
            return 0, b""
        if self._preview[0] != count:
            image = frame.to_image()
            image.thumbnail((width, width))
            self._preview = (count, _jpeg(image, 70))
        return self._preview


_watching: dict[str, Watch] = {}


def begin(urls: list[str]) -> tuple[str, Watch]:
    token = secrets.token_urlsafe(24)
    _watching[token] = watch = Watch(urls).start()
    return token, watch


def watching(token: str) -> Watch | None:
    return _watching.get(token)


def end(token: str) -> None:
    watch = _watching.pop(token, None)
    if watch:
        watch.stop()
