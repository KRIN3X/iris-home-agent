#!/usr/bin/env python3
"""Music, through Music Assistant, on the speaker of the station asking.

Music Assistant runs beside Home Assistant (~/homelab/music-assistant) and is
reached through its Home Assistant integration: `music_assistant.search` finds
what was asked for across every provider it has (Spotify, YouTube Music,
radio), `music_assistant.play_media` plays it, and the player is an ordinary
media_player for everything else. In the kitchen the player is the SendSpin
Player app on the Echo Show, a native app beside the station page rather than
a player inside it: an audio engine in the page shares the WebView with the
microphone, and on this 1 GB device that is what once starved it to death.

Music and the microphone do not mix. Singing reads as somebody talking, and a
speaker playing a foot from the microphone drowns the person who is. So the
music is paused whenever Iris is awake and picked up again when she goes back
to sleep, and something asked for in a conversation starts once the reply
about it has been said and the conversation has closed.

The app and the station page share one volume: SendSpin's is the device's
media volume, which is also Iris's voice. Turning the music down turned her
down with it, and on 2026-10-24 the first test track at 9/15 had somebody
press the volume button twelve times, leaving her at 0/15 and silent. So the
volume is kept as two levels, like a phone's ringer and media: whatever it is
while music plays is the music's, whatever it is otherwise is hers, and each
is put back when the other one stops.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import unicodedata
from typing import Awaitable, Callable

from loguru import logger

from house import ha_call, ha_get

KINDS = ("track", "artist", "album", "playlist", "radio")

# Steps for "louder" and "quieter", in volume points.
STEP = float(os.environ.get("KITCHEN_MUSIC_STEP", "0.1"))

# Below this "quieter" stops rather than going silent, so that a run of
# "quieter" never leaves it playing inaudibly.
FLOOR = 0.05

# Starting levels, on Music Assistant's scale. SendSpin turns that into the
# device's 15 steps through a cube root, so 0.1 is 7/15 and 0.52 is 12/15,
# Iris's level since setup.
MUSIC_VOLUME = float(os.environ.get("KITCHEN_MUSIC_VOLUME", "0.1"))
VOICE_VOLUME = float(os.environ.get("KITCHEN_VOICE_VOLUME", "0.52"))

# The page's now-playing bar (`now_playing`). Music paused by hand stays on it
# this long, so it can be started again from there; paused by a conversation
# it stays until the music carries on.
PAUSED_SHOWN = float(os.environ.get("KITCHEN_MUSIC_PAUSED_SHOWN", "300"))

# How long promised music has to be reported playing before it counts as not
# having started. Music Assistant answers play_media before the stream is up.
START_WAIT = float(os.environ.get("KITCHEN_MUSIC_START_WAIT", "12"))

# Music Assistant's own Spotify calls do not retry a failed connection, and
# HA reports every MA error as a bare 500, so any failed start is tried again
# (3 tries, 3 s apart) before Iris says it did not start. The misses seen so
# far ("Network is unreachable", DNS timeouts) were over within seconds.
START_TRIES = int(os.environ.get("KITCHEN_MUSIC_START_TRIES", "3"))
START_RETRY = float(os.environ.get("KITCHEN_MUSIC_START_RETRY", "3"))

_entry: dict[str, str | None] = {"id": None}


async def config_entry() -> str:
    """The Music Assistant integration's config entry, which its services need."""
    if not _entry["id"]:
        entries = await ha_get("config/config_entries/entry?domain=music_assistant")
        loaded = [e for e in entries or [] if e.get("state") == "loaded"]
        if not loaded:
            raise RuntimeError("Music Assistant is not connected to Home Assistant")
        _entry["id"] = loaded[0]["entry_id"]
    return _entry["id"]


def _fold(text: str) -> str:
    bare = unicodedata.normalize("NFD", (text or "").lower())
    bare = "".join(c for c in bare if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", bare).split())


def _artists(item: dict) -> str:
    return ", ".join(a.get("name", "") for a in item.get("artists") or [] if a.get("name"))


def describe(item: dict) -> str:
    """How a found item is said: "Emozioni by Lucio Battisti"."""
    name = item.get("name") or "?"
    by = _artists(item)
    return f"{name} by {by}" if by and item.get("media_type") in ("track", "album") else name


def best(results: dict, query: str, kind: str | None) -> dict | None:
    """The item that was meant, out of a search across every kind.

    An exact name beats a first result. With no kind given, an artist of that
    name wins only when the top songs and albums are theirs: "metti Battisti"
    is the man, but "Bohemian Rhapsody" is Queen's song, not the obscure band
    that took its name. Within a kind Music Assistant's own order stands.
    """
    order = [kind] if kind else ["artist", "track", "album", "playlist", "radio"]
    wanted = _fold(query)
    found = {k: results.get(f"{k}s") or results.get(k) or [] for k in order}

    def exact(k: str) -> dict | None:
        for item in found.get(k, []):
            if _fold(item.get("name", "")) == wanted:
                return {**item, "media_type": item.get("media_type") or k}
        return None

    if not kind and (artist := exact("artist")):
        top = [*found.get("track", [])[:3], *found.get("album", [])[:3]]
        if not top or any(wanted in _fold(_artists(item)) for item in top):
            return artist
        order = [*order[1:], "artist"]
    for k in order:
        if item := exact(k):
            return item
    for k in ("artist", "playlist", "radio", "album", "track") if not kind else order:
        if items := found.get(k):
            return {**items[0], "media_type": items[0].get("media_type") or k}
    return None


class Music:
    """One station's player, and what a conversation has done to it."""

    def __init__(self, player: str) -> None:
        self.player = player
        # Paused by a conversation, to be picked up again after it.
        self._held = False
        # Asked for in a conversation, to start when it ends.
        self._queued: dict | None = None
        self._skip: str | None = None
        # A wake and a sleep a moment apart must pause and resume in that
        # order, or the music stays paused until the next conversation.
        self._lock = asyncio.Lock()
        self.music_volume = MUSIC_VOLUME
        self.voice_volume = VOICE_VOLUME
        # Whether the device is at the music's level rather than hers.
        self._at_music_level = False
        # Set whenever this changes the player, so the now-playing bar
        # follows at once rather than at its next look.
        self.changed = asyncio.Event()
        self._paused_at: float | None = None
        # Iris has said the music is coming ("starts when you have finished
        # speaking"). If it then fails, `on_failed` (the session's) is told
        # why, so she says so: on 2026-10-31 17:44 Music Assistant could not
        # reach Spotify, and the jazz she had announced just never came.
        self._promised = False
        self.on_failed: Callable[[str], Awaitable[None]] | None = None

    async def state(self) -> dict:
        return await ha_get(f"states/{self.player}")

    async def _media(self, service: str, **extra) -> None:
        await ha_call("media_player", service, {"entity_id": self.player, **extra})
        self.changed.set()

    async def now_playing(self) -> dict | None:
        """What the page's now-playing bar shows, or None for no bar: the
        title, who by, whether it is playing, and the music's own volume."""
        state = await self.state()
        attrs = state.get("attributes") or {}
        status = state.get("state")
        if status == "paused" and not self._held:
            self._paused_at = self._paused_at or time.monotonic()
            if time.monotonic() - self._paused_at > PAUSED_SHOWN:
                return None
        elif status == "playing":
            self._paused_at = None
        elif not self._held:
            self._paused_at = None
            return None
        # Playing, the device is at the music's level; otherwise at Iris's.
        level = attrs.get("volume_level") if status == "playing" else None
        title = attrs.get("media_title") or attrs.get("media_album_name")
        return {
            "playing": status == "playing",
            "title": title or attrs.get("source") or attrs.get("friendly_name") or "Music",
            "by": attrs.get("media_artist") if title else None,
            "volume": round(100 * float(level if level is not None else self.music_volume)),
        }

    async def resume_now(self) -> None:
        """The page's play button, with no conversation going: carry on at
        the music's volume."""
        async with self._lock:
            self._held = False
            if not self._at_music_level:
                level = ((await self.state()).get("attributes") or {}).get("volume_level")
                if level is not None:
                    self.voice_volume = float(level)
                await self._set_volume(self.music_volume)
                self._at_music_level = True
            await self._media("media_play")
            logger.info(f"music: carrying on on {self.player} (from the display)")

    async def step_volume(self, steps: int) -> None:
        """The page's − and + buttons: the music's volume, heard at once if
        it is playing, otherwise when it next does."""
        async with self._lock:
            state = await self.state()
            playing = state.get("state") == "playing"
            level = (state.get("attributes") or {}).get("volume_level")
            base = float(level) if playing and level is not None else self.music_volume
            self.music_volume = round(max(FLOOR, min(1.0, base + steps * STEP)), 3)
            if playing:
                await self._set_volume(self.music_volume)
                self._at_music_level = True
            self.changed.set()

    async def find(self, query: str, kind: str | None = None, artist: str | None = None) -> dict | None:
        data: dict = {
            "config_entry_id": await config_entry(),
            "name": query,
            "limit": 5,
            "media_type": [kind] if kind else list(KINDS),
        }
        if artist:
            data["artist"] = artist
        reply = await ha_call("music_assistant", "search", data, response=True, timeout=20)
        return best((reply or {}).get("service_response") or {}, query, kind)

    async def ready(self) -> str | None:
        """Why the player cannot play, or None if it can."""
        try:
            state = (await self.state())["state"]
        except Exception as err:  # noqa: BLE001
            return f"the speaker cannot be reached ({err})"
        if state in ("unavailable", "unknown"):
            return "the speaker here is not connected to Music Assistant"
        return None

    def queue(self, item: dict) -> None:
        """Play `item` once the conversation is over."""
        self._queued = item
        self._skip = None
        self._held = False
        self._promised = True

    async def play(self, item: dict) -> None:
        kind = item.get("media_type") or "track"
        await ha_call(
            "music_assistant",
            "play_media",
            {
                "entity_id": self.player,
                "media_id": item.get("uri") or item.get("name"),
                "media_type": kind,
                "enqueue": "replace",
                # One track would otherwise be over in three minutes; with
                # radio mode it carries on with music like it.
                "radio_mode": kind == "track",
            },
            timeout=20,
        )
        self.changed.set()
        logger.info(f"music: playing {describe(item)} on {self.player}")

    async def _set_volume(self, level: float) -> None:
        await self._media("volume_set", volume_level=round(level, 3))

    async def hold(self) -> None:
        """Pause for a conversation, if anything is playing, and give Iris
        her own volume back."""
        async with self._lock:
            try:
                state = await self.state()
                level = (state.get("attributes") or {}).get("volume_level")
                playing = state["state"] == "playing"
                if playing:
                    if level is not None:
                        self.music_volume = float(level)
                    await self._media("media_pause")
                    self._held = True
                    logger.info(f"music: paused on {self.player} while Iris listens")
                # Also when the music has stopped by itself since: the device
                # is still at its level.
                if (playing or self._at_music_level) and level != self.voice_volume:
                    await self._set_volume(self.voice_volume)
                self._at_music_level = False
            except Exception as err:  # noqa: BLE001
                logger.warning(f"music: could not pause {self.player}: {err}")

    async def carry_on(self) -> None:
        """After a conversation: what was asked for, else what was playing."""
        failed = None
        async with self._lock:
            queued, skip, held, promised = self._queued, self._skip, self._held, self._promised
            self._queued = self._skip = None
            self._held = self._promised = False
            if not (queued or held or skip):
                return
            try:
                if not self._at_music_level:
                    level = ((await self.state()).get("attributes") or {}).get("volume_level")
                    if level is not None:
                        self.voice_volume = float(level)
                await self._set_volume(self.music_volume)
                self._at_music_level = True
                for attempt in range(START_TRIES):
                    try:
                        if queued:
                            await self.play(queued)
                        else:
                            if skip:
                                await self._media(skip)
                                skip = None
                            await self._media("media_play")
                            logger.info(f"music: carrying on on {self.player}")
                        break
                    except Exception as err:  # noqa: BLE001
                        if attempt == START_TRIES - 1:
                            raise
                        logger.warning(
                            f"music: start failed on {self.player} ({err}); "
                            f"trying again in {START_RETRY:.0f} s"
                        )
                        await asyncio.sleep(START_RETRY)
                if promised and not await self._started():
                    raise RuntimeError(f"the player was still not playing after {START_WAIT:.0f} s")
            except Exception as err:  # noqa: BLE001
                logger.warning(f"music: could not carry on on {self.player}: {err}")
                failed = str(err)
        # Outside the lock: saying so pauses the music first (`hold`).
        if failed and promised and self.on_failed:
            try:
                await self.on_failed(failed)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"music: could not say the music failed: {err}")

    async def _started(self) -> bool:
        """Whether the player reports playing within START_WAIT."""
        deadline = time.monotonic() + START_WAIT
        while True:
            if (await self.state()).get("state") == "playing":
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.5)

    async def control(self, action: str, value: float | None = None) -> dict:
        """Pause, stop, skip and volume, said during a conversation.

        Anything that should be heard waits for the conversation to end, like
        a new request does: the music is held while Iris listens.
        """
        state = await self.state()
        attrs = state.get("attributes") or {}
        playing = state["state"] in ("playing", "paused") or self._held
        if action == "what_is_playing":
            if not playing:
                return {"playing": False}
            out = {"playing": True, "title": attrs.get("media_title"), "artist": attrs.get("media_artist")}
            if album := attrs.get("media_album_name"):
                out["album"] = album
            return {k: v for k, v in out.items() if v}
        if action in ("pause", "stop"):
            self._held = self._promised = False
            self._queued = self._skip = None
            if state["state"] in ("playing", "paused"):
                await self._media("media_stop" if action == "stop" else "media_pause")
            return {"ok": True, "music": "stopped" if action == "stop" else "paused"}
        if action == "resume":
            if state["state"] not in ("playing", "paused"):
                return {"error": "Nothing has been playing here to carry on with."}
            self._held = self._promised = True
            return {"ok": True, "starts": "when you have finished speaking"}
        if action in ("next", "previous"):
            if not playing:
                return {"error": "Nothing is playing here."}
            self._skip = "media_next_track" if action == "next" else "media_previous_track"
            self._promised = True
            return {"ok": True, "starts": "when you have finished speaking"}
        # The music's own level, not the device's: during a conversation the
        # device is at Iris's, and the new level is heard when the music is.
        volume = self.music_volume
        if action == "louder":
            volume = min(1.0, volume + STEP)
        elif action == "quieter":
            volume = max(FLOOR, volume - STEP)
        elif action == "set_volume":
            if value is None:
                return {"error": "set_volume needs a percentage."}
            volume = max(FLOOR, min(1.0, float(value) / 100))
        else:
            return {
                "error": (
                    f"Unknown action {action!r}. music_control only does what_is_playing, pause, "
                    "resume, stop, next, previous, louder, quieter and set_volume, for the music "
                    "on the speaker; a video on a TV is control_device with play_video."
                )
            }
        self.music_volume = round(volume, 3)
        if state["state"] == "playing" and self._at_music_level:
            await self._set_volume(self.music_volume)
        self.changed.set()
        return {"ok": True, "music_volume_percent": round(volume * 100)}


_players: dict[str, Music] = {}


def for_player(player: str) -> Music:
    """One per player, across the sessions that come and go at its station."""
    if player not in _players:
        _players[player] = Music(player)
    return _players[player]


async def wait_for_reply(speaking, timeout: float = 20.0, start: float = 6.0, settle: float = 1.0) -> None:
    """Until the reply being given now has been said, or never started.

    Said means `settle` seconds without speech: a reply in two sentences has
    a gap between them, and the music must not come in over the second."""
    began = time.monotonic()
    while not speaking() and time.monotonic() - began < start:
        await asyncio.sleep(0.1)
    quiet_since = None
    while time.monotonic() - began < timeout:
        if speaking():
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= settle:
            return
        await asyncio.sleep(0.1)
