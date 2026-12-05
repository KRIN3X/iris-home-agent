#!/usr/bin/env python3
"""The places the assistant can be spoken to, from `stations.yaml`.

There used to be one: the Echo Show in the kitchen, and "here" meant the
kitchen everywhere in the code. A second device in Alex's bedroom made
"here" a property of the session instead — which room the TV in "turn the TV
off" is, whether the kitchen camera can see who is talking, where a timer
rings, and what a message sent from it says it came from.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from loguru import logger

import config

PATH = Path(os.environ.get("KITCHEN_STATIONS", config.file("stations.yaml")))
DEFAULT = "kitchen"


@dataclass(frozen=True)
class Station:
    id: str
    area: str
    name: str
    device: str
    camera: bool = False
    errands: bool = False
    light: str = ""
    adb: str = ""
    browser: str = ""
    devtools: str = ""
    url_env: str = ""
    watch: bool = False
    theme: str = "dark"
    language: str = "en"
    standby: str = "wake"
    look: str = "plain"
    speaker: str = ""
    player: str = ""
    keep_conversations: bool = False
    front_camera: bool = False
    # The front camera's stream, which look_here takes its photo from
    # (snapshots.py): go2rtc's restream, then the phone itself, whose login
    # is `eye_secret` in the secrets file.
    eye: str = ""
    eye_direct: str = ""
    eye_secret: str = ""
    wake_port: int = 0
    restore_volume: int = 0
    climate: bool = False
    wake_words: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.wake_words, (list, str)):
            words = [self.wake_words] if isinstance(self.wake_words, str) else self.wake_words
            object.__setattr__(self, "wake_words", tuple(str(w).strip().lower() for w in words if str(w).strip()))

    @property
    def label(self) -> str:
        """For message prefixes: "Kitchen", "Alex's bedroom"."""
        bare = re.sub(r"^the\s+", "", self.name, flags=re.I)
        return bare[:1].upper() + bare[1:]

    @property
    def url(self) -> str:
        """The page to open on the device. Without its own variable a station
        is the kitchen's page with `?at=<id>`, which is all that differs."""
        own = os.environ.get(self.url_env, "") if self.url_env else ""
        if own or self.id == DEFAULT:
            return own
        kitchen = os.environ.get(KITCHEN.url_env, "")
        if not kitchen:
            return ""
        return kitchen.split("?")[0] + "?at=" + self.id


# The kitchen when stations.yaml cannot be read: the station with the camera,
# known by nothing more than that.
FALLBACK = Station(
    id="kitchen",
    area="kitchen",
    name="the kitchen",
    device="a smart display",
    camera=True,
    errands=True,
    url_env="KITCHEN_DISPLAY_URL",
)
KITCHEN = FALLBACK

_cache: tuple[float | None, dict[str, Station]] = (None, {})


def all_stations(path: Path | None = None) -> dict[str, Station]:
    """Every station, re-read when the file changes. Never empty: without a
    readable file the kitchen is still there, as it always was."""
    global _cache
    path = path or PATH
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {FALLBACK.id: FALLBACK}
    if _cache[0] == mtime and _cache[1]:
        return _cache[1]
    try:
        raw = yaml.safe_load(path.read_text()) or {}
        fields = set(Station.__dataclass_fields__) - {"id"}
        loaded = {
            str(key): Station(id=str(key), **{k: v for k, v in (spec or {}).items() if k in fields})
            for key, spec in raw.items()
        }
    except Exception as err:  # noqa: BLE001
        logger.warning(f"{path.name} unreadable ({err}); keeping the previous stations")
        return _cache[1] or {FALLBACK.id: FALLBACK}
    loaded.setdefault(FALLBACK.id, FALLBACK)
    _cache = (mtime, loaded)
    logger.info(
        f"{path.name}: "
        + ", ".join(f"{s.id} ({s.name}, {'camera' if s.camera else 'voice only'})" for s in loaded.values())
    )
    return loaded


def station(at: str | None) -> Station | None:
    """The station a page says it is. No `at` is the kitchen; an unknown one
    is None, so a mistyped URL is refused instead of replacing the kitchen."""
    known = all_stations()
    key = (at or DEFAULT).strip().lower()
    return known.get(key)


# The kitchen as stations.yaml describes it, for code that only ever means it.
KITCHEN = all_stations()[FALLBACK.id]
