#!/usr/bin/env python3
"""The household saying "Iris", recorded to train the wake word on real voices.

The phones and Alexa have you say the wake word a few times; this is that.
Every Italian "Iris" the model was trained on is synthetic, from two voices,
and the tests built from more voices disagree on which model is better
(2026-10-31, progress note). A few dozen real ones settle it and train the
next model.

Alex agreed on 2026-10-31 to keep them only until a training run has
used them: ~/iris_wake/real_takes.py takes them in and `purge` deletes them.
Whatever is left after KEEP_DAYS is deleted here regardless, and anyone may
have theirs deleted by asking. Recording happens only inside a session that
Alex starts, with the person's agreement, the display saying so.

Each take is cut by the wake gate's own voice detector from the very audio
the wake word service hears, so it is the microphone, the room and the
distance the model will meet. Whether the live model caught it is noted too.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
import unicodedata
import wave
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from loguru import logger

import config

DIR = Path(os.environ.get("KITCHEN_WAKE_TAKES", config.data("wake_takes")))
KEEP_DAYS = 30
RATE = 16000
TARGET = 10
SESSION_SECONDS = 240
# Seconds of voice in a take: "Iris" said slowly is about 0.7 s; a whole
# sentence is not a take, and under 0.2 s is a knock or a breath.
MIN_VOICE, MAX_VOICE = 0.2, 1.5
# Audio kept either side of the voice, as the training clips have.
PAD = 0.5
# Silence that ends a take.
GAP = 0.6
# A detection this long after the voice ended still counts as catching it:
# the service runs a little behind the microphone.
CAUGHT_WITHIN = 1.5


def slug(name: str) -> str:
    """A folder name: "Zoë" and "Zoe" are one person and one folder."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_") or "someone"


@dataclass
class Take:
    voice_from: float
    voice_to: float
    pcm: bytes
    caught: bool = False

    @property
    def voice_seconds(self) -> float:
        return self.voice_to - self.voice_from


@dataclass
class Session:
    person: str
    station: str
    on_over: Callable[[dict], Awaitable[None]] | None = None
    target: int = TARGET
    started: float = field(default_factory=time.monotonic)
    asked_at: float = field(default_factory=time.monotonic)
    # Heard since the last take was asked for, newest last.
    heard: list[Take] = field(default_factory=list)
    kept: list[tuple[Path, Take]] = field(default_factory=list)
    not_kept: list[str] = field(default_factory=list)


class Recorder:
    """One per station, fed by its wake gate. A session at a time."""

    def __init__(self, station: str) -> None:
        self.station = station
        self.session: Session | None = None
        self._before: deque[bytes] = deque(maxlen=int(PAD * RATE / 512) + 1)
        self._open: Take | None = None
        self._recent: deque[Take] = deque(maxlen=4)
        self._timer: asyncio.Task | None = None
        self._report: dict | None = None

    @property
    def active(self) -> bool:
        return self.session is not None

    # -- what the tools ask ---------------------------------------------------

    def start(self, person: str, on_over: Callable[[dict], Awaitable[None]] | None = None) -> dict:
        expire()
        if self.session and self.session.person != person:
            old, self.session = self.session, None
            asyncio.create_task(self._close(old, "another recording started"))
        if not self.session:
            self.session = Session(person, self.station, on_over)
        self.session.asked_at = time.monotonic()
        self.session.heard.clear()
        self._restart_timer()
        logger.info(f"wake takes: recording {person} saying the wake word at {self.station}")
        return {"person": person, "number": len(self.session.kept) + 1, "of": self.session.target}

    async def next(self, said_it: bool = True) -> dict:
        """After they said it: keep the take, or not, and ask for the next."""
        session = self.session
        if session is None:
            return self._report or {"error": "No wake word recording is running."}
        await self._settle()
        heard, session.heard = session.heard, []
        if not said_it:
            last = "not kept: it was not the wake word"
        elif not heard:
            last = "nothing was heard"
        else:
            take = heard[-1]
            if take.voice_seconds > MAX_VOICE:
                last = "not kept: too long, just the one word"
            else:
                session.kept.append((self._save(session, take), take))
                last = "kept"
        if last != "kept":
            session.not_kept.append(last)
        logger.info(f"wake takes: {session.person} {len(session.kept)}/{session.target}: {last}")
        session.asked_at = time.monotonic()
        self._restart_timer()
        if len(session.kept) >= session.target:
            return {"last": last, "done": True, **await self.finish()}
        return {"last": last, "number": len(session.kept) + 1, "of": session.target}

    async def finish(self, why: str = "") -> dict:
        session, self.session = self.session, None
        if session is None:
            return self._report or {"error": "No wake word recording is running."}
        if self._timer and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None
        return await self._close(session, why)

    async def _close(self, session: Session, why: str = "") -> dict:
        # The service runs behind the microphone: the last take's detection
        # can land after it was kept.
        if session.kept and not session.kept[-1][1].caught:
            await asyncio.sleep(0.5)
        self._write_index(session)
        caught = sum(take.caught for _path, take in session.kept)
        report = {
            "person": session.person, "kept": len(session.kept),
            "caught_by_the_current_model": caught,
        }
        if session.not_kept:
            report["not_kept"] = len(session.not_kept)
        if why:
            report["ended"] = why
        self._report = report
        logger.info(f"wake takes: over: {report}")
        if session.on_over:
            try:
                await session.on_over(report)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"wake takes: report failed: {err}")
        return report

    # -- what the wake gate feeds ---------------------------------------------

    def feed(self, piece: bytes, voiced: bool, now: float | None = None) -> None:
        """One voice-detector chunk (512 samples at 16 kHz) and its verdict."""
        if self.session is None:
            return
        now = time.monotonic() if now is None else now
        seconds = len(piece) / 2 / RATE
        take = self._open
        if take is None:
            if voiced:
                take = self._open = Take(now - seconds, now, b"".join(self._before) + piece)
            else:
                self._before.append(piece)
            return
        take.pcm += piece
        if voiced:
            take.voice_to = now
        elif now - take.voice_to >= GAP:
            self._end_take(now)

    def _end_take(self, now: float) -> None:
        take, self._open = self._open, None
        self._before.clear()
        # Trim the silence beyond PAD after the voice.
        extra = int((now - take.voice_to - PAD) * RATE) * 2
        if extra > 0:
            take.pcm = take.pcm[:-extra]
        if take.voice_seconds >= MIN_VOICE and take.voice_from >= self.session.asked_at - PAD:
            self.session.heard.append(take)
            self._recent.append(take)

    def detected(self, now: float | None = None) -> None:
        """The live wake word model fired."""
        now = time.monotonic() if now is None else now
        # One detection is one take: the newest it could be for.
        for take in reversed([*self._recent, *([self._open] if self._open else [])]):
            if take.voice_from - 0.3 <= now <= take.voice_to + CAUGHT_WITHIN:
                take.caught = True
                return

    # -- internals ------------------------------------------------------------

    async def _settle(self, wait: float = 0.3) -> None:
        """Close the take just said: the model can answer before the silence
        that would close it has passed, and while a tool runs the microphone
        is held shut, so that silence never comes."""
        deadline = time.monotonic() + wait
        while self._open is not None and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if self._open is not None:
            self._end_take(time.monotonic())

    def _restart_timer(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._timer = asyncio.create_task(self._expire_session())

    async def _expire_session(self) -> None:
        await asyncio.sleep(SESSION_SECONDS)
        await self.finish("it ran out of time")

    def _folder(self, session: Session) -> Path:
        folder = DIR / session.station / slug(session.person)
        folder.mkdir(parents=True, exist_ok=True)
        for path in (DIR, DIR / session.station, folder):
            path.chmod(0o700)
        return folder

    def _save(self, session: Session, take: Take) -> Path:
        path = self._folder(session) / f"{datetime.now():%Y%m%d-%H%M%S}-{len(session.kept) + 1:02d}.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(take.pcm)
        path.chmod(0o600)
        return path

    def _write_index(self, session: Session) -> None:
        if not session.kept:
            return
        index = self._folder(session) / "index.jsonl"
        with index.open("a") as log:
            for path, take in session.kept:
                log.write(json.dumps({
                    "file": path.name, "person": session.person, "station": session.station,
                    "voice_seconds": round(take.voice_seconds, 2), "caught": take.caught,
                }) + "\n")
        index.chmod(0o600)


def delete(person: str | None = None) -> int:
    """Delete someone's takes, at every station, or everyone's. How many went."""
    if not DIR.exists():
        return 0
    gone = 0
    for station in [p for p in DIR.iterdir() if p.is_dir()]:
        for folder in [p for p in station.iterdir() if p.is_dir()]:
            if person is None or folder.name == slug(person):
                gone += len(list(folder.glob("*.wav")))
                shutil.rmtree(folder, ignore_errors=True)
    logger.info(f"wake takes: deleted {gone} for {person or 'everyone'}")
    return gone


def expire(now: datetime | None = None) -> int:
    """Delete takes older than KEEP_DAYS."""
    if not DIR.exists():
        return 0
    cutoff = ((now or datetime.now()) - timedelta(days=KEEP_DAYS)).timestamp()
    gone = 0
    for path in DIR.glob("*/*/*.wav"):
        if path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)
            gone += 1
    if gone:
        logger.info(f"wake takes: {gone} older than {KEEP_DAYS} days deleted")
    return gone


_expiry: asyncio.Task | None = None


def start_expiry() -> None:
    global _expiry
    if _expiry is None or _expiry.done():
        async def loop() -> None:
            while True:
                await asyncio.to_thread(expire)
                await asyncio.sleep(3600)

        _expiry = asyncio.create_task(loop())
