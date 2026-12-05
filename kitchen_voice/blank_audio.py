#!/usr/bin/env python3
"""Short-lived recordings of the kitchen turns that came back with no words.

A blank transcription cancels the reply and two close the conversation, so
when a blank is really somebody talking, they are simply not heard. Whether
the blanks are quiet speech, kitchen noise, or speech the browser's noise
suppression ate decides the fix, and only the audio can say which.

Alex agreed on 2026-10-17 to keep them for 48 hours. Recording happens
only while `UNTIL` holds a time still to come; when it passes, everything
here is deleted, by `expire()` running inside the service and again at every
turn in case the service was down at the moment. Kitchen only: bot.py never
asks for the bedroom's.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import wave
from datetime import datetime
from pathlib import Path

from loguru import logger

DIR = Path(os.environ.get("KITCHEN_BLANK_AUDIO", Path(__file__).with_name("blank_audio")))
UNTIL = DIR / "UNTIL"

_expiry: asyncio.Task | None = None


def deadline() -> datetime | None:
    try:
        return datetime.fromisoformat(UNTIL.read_text().strip())
    except (OSError, ValueError):
        return None


def active() -> bool:
    """Recording is on, and the deadline still to come. Past it, clean up."""
    until = deadline()
    if until is None:
        return False
    if datetime.now() >= until:
        clear()
        return False
    return True


def clear() -> None:
    if DIR.exists():
        shutil.rmtree(DIR, ignore_errors=True)
        logger.info(f"blank-turn recordings deleted ({DIR})")


def keep(pcm: bytes, rate: int, meta: dict) -> Path | None:
    """Write one blank turn and its readings, owner-only."""
    if not active():
        return None
    DIR.chmod(0o700)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = DIR / f"{stamp}_{meta.get('seconds', 0):.1f}s.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm)
    path.chmod(0o600)
    index = DIR / "index.jsonl"
    with index.open("a") as log:
        log.write(json.dumps({"file": path.name, "at": stamp, **meta}) + "\n")
    index.chmod(0o600)
    logger.info(f"blank turn kept for diagnosis: {path.name}")
    return path


async def expire() -> None:
    """Delete everything when the deadline passes, without waiting for a turn."""
    while (until := deadline()) is not None:
        left = (until - datetime.now()).total_seconds()
        if left <= 0:
            clear()
            return
        await asyncio.sleep(min(left, 3600))


def start_expiry() -> None:
    """Once per process, from inside the event loop."""
    global _expiry
    if _expiry is None or _expiry.done():
        _expiry = asyncio.get_running_loop().create_task(expire())
