#!/usr/bin/env python3
"""What is going on in the house right now, kept warm for the next wake word.

Until now the assistant knew two things when woken: who the camera thought
was there, and the time. Everything else it had to go and look up, and so it
mostly did not. This keeps a running picture instead, so that "is anyone
upstairs watching TV", "did Nonno go out" or "what is he doing" are answered
from context, and so that the answer to an ordinary question can take the
room into account.

Two layers, very different in cost:

**House state, every few seconds, local.** Frigate's people count and zones,
the front door and the last crossing through it, how many are home, and what
the televisions are doing. One Home Assistant request; nothing leaves the
house.

**A look at the room, every few minutes, only while someone is in view.**
One frame from Frigate, described by a small vision model. This is the one
part that sends the kitchen camera to the cloud, which the original design
avoided on purpose ("a frame only on request"). It is on because the
household asked for the assistant to work with the camera continuously; it
only runs when the camera already sees a person, keeps no frames, and
`KITCHEN_SCENE_SECONDS=0` turns it off entirely.

The same look doubles as a **safety watch**. If the frame shows something
like a person on the floor, it is checked again a few seconds later, and if
it is still there Alex gets an alert with the photo. A single frame
never alerts, because a man bending to pick something up looks a lot like a
fall in one still.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import urllib.request
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path

from loguru import logger

import config
import devices
import outbox
import people
from house import ha_states, secret, voice_model

POLL_SECONDS = float(os.environ.get("KITCHEN_SITUATION_POLL", "10"))
SCENE_SECONDS = float(os.environ.get("KITCHEN_SCENE_SECONDS", "180"))
SCENE_STALE = float(os.environ.get("KITCHEN_SCENE_STALE", "900"))
SAFETY = os.environ.get("KITCHEN_SAFETY_WATCH", "1") == "1"
SAFETY_RECHECK = float(os.environ.get("KITCHEN_SAFETY_RECHECK", "15"))

FRAME = os.environ.get(
    "KITCHEN_FRAME_URL", f"{config.service('frigate')}/api/{config.camera('kitchen')}/latest.jpg?height=540&quality=80"
)
# The eye follows the voice model, so that falling back to Gemini when OpenAI
# is unavailable keeps the safety watch running too. Gemini is reached
# through its OpenAI-compatible endpoint, so the request is the same.
EYE_PROVIDER = voice_model()
EYE_MODEL = os.environ.get(
    # Lite, because the full flash model took over 40 s a frame (2026-10-18).
    "KITCHEN_EYE_MODEL", "gemini-flash-lite-latest" if EYE_PROVIDER == "gemini" else "gpt-5.4-mini"
)
ALERT_PHOTO = Path(os.environ.get("KITCHEN_ALERT_PHOTO", "/tmp/kitchen_alert.jpg"))

# How far back the briefing's history goes: changes noticed in the house, and
# who the kitchen camera saw.
ACTIVITY_HOURS = float(os.environ.get("KITCHEN_ACTIVITY_HOURS", "2"))
FRIGATE = os.environ.get("KITCHEN_FRIGATE_URL", config.service("frigate"))
FRONT_DOOR = config.entity("front_door")
DOOR_CROSSING = config.entity("front_door_crossing")
EVENTS_SECONDS = 60
# Camera sightings of one person closer together than this are one visit.
VISIT_GAP = 180

CLIMATE = {
    "temperature": lambda v: f"{v} °C",
    "humidity": lambda v: f"{v}% humidity",
    "carbon_dioxide": lambda v: f"CO2 {v} ppm",
}

# Frigate zones, by what they are called out loud.
ZONES = {
    "kitchen_work_area": "at the counter and stove",
    "dining_area": "at the dining table",
    "bar_colazione": "at the breakfast bar",
    "walkway": "in the walkway",
    "door_out": "by the front door",
    "balcony": "on the balcony",
}


def _hm(stamp: float) -> str:
    return datetime.fromtimestamp(stamp).strftime("%H:%M")


def _clock(iso: str | None) -> str:
    """Home Assistant's UTC ISO time as local HH:MM."""
    try:
        return datetime.fromisoformat(str(iso)).astimezone().strftime("%H:%M")
    except ValueError:
        return "an unknown time"


def kitchen_events(hours: float = ACTIVITY_HOURS, timeout: float = 5) -> list[dict]:
    """Frigate's person events in the kitchen, oldest first."""
    after = int(time.time() - hours * 3600)
    url = f"{FRIGATE}/api/events?camera={config.camera('kitchen')}&label=person&after={after}&limit=100&include_thumbnails=0"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return sorted(json.load(response), key=lambda e: e.get("start_time") or 0)


def visits(events: list[dict]) -> list[dict]:
    """Events merged into visits: one person's sightings less than VISIT_GAP
    apart. Unrecognised people are pooled, since Frigate cannot tell them
    apart either."""
    out: list[dict] = []
    open_by: dict[str, dict] = {}
    for event in events:
        label = event.get("sub_label")
        if isinstance(label, (list, tuple)):
            label = label[0] if label else None
        who = people.spoken_names((label,))[0] if label else "someone unrecognised"
        start = float(event.get("start_time") or 0)
        end = float(event.get("end_time") or time.time())
        current = open_by.get(who)
        if current and start - current["end"] <= VISIT_GAP:
            current["end"] = max(current["end"], end)
            current["zones"] = list(dict.fromkeys(current["zones"] + list(event.get("zones") or [])))
        else:
            current = {"who": who, "start": start, "end": end, "zones": list(event.get("zones") or [])}
            open_by[who] = current
            out.append(current)
    return out


def grab_frame(url: str = FRAME, timeout: float = 5) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return reply.read()


def ask_eye(
    image: bytes, question: str, as_json: bool = False, timeout: float = 30, detail: str = "low"
) -> str:
    """One frame and one question to a small vision model.

    "low" detail for the background look, which only needs the gist and runs
    every few minutes; "auto" when somebody has asked a specific question.
    """
    payload = {
        "model": EYE_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
                        "detail": detail,
                    },
                },
            ],
        }],
    }
    if as_json:
        payload["response_format"] = {"type": "json_object"}
    if EYE_PROVIDER == "gemini":
        url, key = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GOOGLE_API_KEY"
        payload["reasoning_effort"] = "low"
    else:
        url, key = "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {secret(key)}",
            "Content-Type": "application/json",
        },
    )
    body = json.loads(urllib.request.urlopen(request, timeout=timeout).read())
    return body["choices"][0]["message"]["content"]


SCENE_QUESTION = (
    "This is a live frame from a home kitchen camera, mounted high in a corner. "
    "Reply with JSON only: {\"scene\": one short sentence on who is there (an "
    "elderly man, a young man, a woman...) and what they are doing, plus anything "
    "a household assistant should know (food on the stove, a pot steaming, the "
    "table laid, the room dark), \"concern\": null, or a few words ONLY if "
    "something looks like an emergency right now: a person lying or sitting on the "
    "floor, a fall, smoke or fire, someone clearly in distress}. Be literal; do not "
    "guess at names. Night-vision frames are black and white; that is normal."
)


_running: Situation | None = None


def running() -> Situation | None:
    """The watch this process started, for tools that report the house."""
    return _running


class Situation:
    """The running picture, and the safety watch."""

    def __init__(self, presence: people.KitchenPresence, registry: devices.Registry) -> None:
        self._presence = presence
        self._registry = registry
        self._task: asyncio.Task | None = None
        self._scene_task: asyncio.Task | None = None
        self._state: dict[str, dict] = {}
        self._scene: tuple[float, str] | None = None
        self._last_look = 0.0
        self._paused = False
        # What changed in the house, as (wall-clock time, sentence), and who
        # wants to hear about it as it happens.
        self._changes: deque[tuple[float, str]] = deque(maxlen=100)
        self._listeners: list[Callable[[str], Awaitable[None]]] = []
        self._visits: list[dict] = []
        self._events_at = 0.0

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        global _running
        _running = self
        if not self._task:
            self._task = asyncio.create_task(self._poll())
        if SCENE_SECONDS > 0 and not self._scene_task:
            self._scene_task = asyncio.create_task(self._watch())

    async def stop(self) -> None:
        for task in (self._task, self._scene_task):
            if task:
                task.cancel()
        self._task = self._scene_task = None

    def pause_looking(self, paused: bool) -> None:
        """No scene calls while a conversation is going: it has its own eye."""
        self._paused = paused

    # -- house state ----------------------------------------------------------

    async def _poll(self) -> None:
        while True:
            try:
                new = {s["entity_id"]: s for s in await ha_states()}
                if self._state:
                    for text in await self.changes(self._state, new):
                        self._noticed(text)
                self._state = new
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.debug(f"situation: could not read the house: {err}")
            if time.monotonic() - self._events_at >= EVENTS_SECONDS:
                self._events_at = time.monotonic()
                try:
                    self._visits = visits(await asyncio.to_thread(kitchen_events))
                except Exception as err:  # noqa: BLE001
                    logger.debug(f"situation: no camera history: {err}")
            await asyncio.sleep(POLL_SECONDS)

    # -- what changed ---------------------------------------------------------

    def listen(self, listener: Callable[[str], Awaitable[None]]) -> None:
        """Be told each change as it is noticed (a conversation in progress)."""
        self._listeners.append(listener)

    def unlisten(self, listener: Callable[[str], Awaitable[None]]) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _noticed(self, text: str) -> None:
        self._changes.append((time.time(), text))
        logger.info(f"situation: {text}")
        for listener in list(self._listeners):
            asyncio.create_task(listener(text))

    async def changes(self, old: dict[str, dict], new: dict[str, dict]) -> list[str]:
        """The differences between two readings worth a sentence: devices the
        assistant knows switching or changing programme, the front door, and
        crossings and the head count it keeps."""
        rules = devices.policy()
        said = []
        try:
            known = {d.entity_id: d for d in await self._registry.devices()}
        except Exception:  # noqa: BLE001
            known = {}

        def state(states, entity):
            return str(states.get(entity, {}).get("state", "unknown"))

        def attr(states, entity, key):
            return (states.get(entity, {}).get("attributes") or {}).get(key)

        for entity, device in known.items():
            before, after = state(old, entity), state(new, entity)
            if "unknown" in (before, after) or "unavailable" in (before, after):
                continue
            where = f"{device.name} in {rules.room_name(device.area)}"
            if device.domain == "media_player":
                was_on, is_on = before not in ("off", "standby"), after not in ("off", "standby")
                title = attr(new, entity, "media_title") or attr(new, entity, "app_name")
                if was_on != is_on:
                    said.append(f"{where} turned {'on' if is_on else 'off'}" + (f" ({title})" if is_on and title else ""))
                elif is_on and title and title != (attr(old, entity, "media_title") or attr(old, entity, "app_name")):
                    said.append(f"{where} now showing {title}")
            elif before != after and after in ("on", "off", "open", "closed"):
                said.append(f"{where} turned {after}" if after in ("on", "off") else f"{where} {after}")

        door_before, door_after = state(old, FRONT_DOOR), state(new, FRONT_DOOR)
        if {door_before, door_after} == {"on", "off"}:
            said.append("front door " + ("opened" if door_after == "on" else "closed"))
        crossing = attr(new, DOOR_CROSSING, "time")
        if crossing and crossing != attr(old, DOOR_CROSSING, "time"):
            who = attr(new, DOOR_CROSSING, "person") or "unknown"
            who = "someone unrecognised" if who == "unknown" else people.spoken_names((who,))[0]
            kind = attr(new, DOOR_CROSSING, "event_type")
            said.append(f"{who} {'came in' if kind == 'enter' else 'went out'} through the front door")
        home_before, home_after = state(old, "counter.house_occupancy"), state(new, "counter.house_occupancy")
        if home_before != home_after and "unknown" not in (home_before, home_after) and home_after != "unavailable":
            said.append(f"people home by the door count: {home_after}")
        return said

    def recent_changes(self, limit: int = 8) -> list[str]:
        since = time.time() - ACTIVITY_HOURS * 3600
        return [
            f"{datetime.fromtimestamp(at).strftime('%H:%M')} {text}"
            for at, text in list(self._changes)[-limit:] if at >= since
        ]

    # -- the room's sensors -----------------------------------------------------

    async def climate(self) -> list[str]:
        """Each room's readings, from the cache, by room."""
        rules = devices.policy()
        rooms: dict[str, list[str]] = {}
        for sensor in await self._registry.sensors():
            say = CLIMATE.get(sensor.attributes.get("device_class"))
            value = self._value(sensor.entity_id)
            if value in ("unknown", "unavailable"):
                value = sensor.state
            if say and value not in ("unknown", "unavailable"):
                rooms.setdefault(rules.room_name(sensor.area), []).append(say(value))
        return [f"{room}: {', '.join(readings)}" for room, readings in rooms.items()]

    def motion(self) -> str:
        entity = self._state.get(config.entity("motion"))
        if not entity:
            return ""
        if entity.get("state") == "on":
            return "movement in the kitchen now"
        # The sensor's own time is when it last switched, which can be long
        # before the camera last saw somebody; the later of the two is right.
        try:
            last = datetime.fromisoformat(str(entity.get("last_changed"))).timestamp()
        except ValueError:
            last = 0.0
        last = max([last] + [v["end"] for v in self._visits])
        return f"last movement in the kitchen at {_hm(last)}" if last else ""

    def activity(self) -> str:
        """Who the kitchen camera saw lately, as visits."""
        if not self._visits:
            return ""
        by: dict[str, list[dict]] = {}
        for visit in self._visits:
            by.setdefault(visit["who"], []).append(visit)
        parts = []
        for who, seen in by.items():
            spans = ", ".join(
                f"{_hm(v['start'])}–{_hm(v['end'])}" if _hm(v["end"]) != _hm(v["start"]) else _hm(v["start"])
                for v in seen[-3:]
            )
            last = seen[-1]
            where = [ZONES[z] for z in last["zones"] if z in ZONES and z != "walkway"]
            parts.append(f"{who} {spans}" + (f" ({', '.join(where[:2])})" if where else ""))
        return "; ".join(parts)

    def _value(self, entity: str) -> str:
        return str(self._state.get(entity, {}).get("state", "unknown"))

    def _attrs(self, entity: str) -> dict:
        return self._state.get(entity, {}).get("attributes") or {}

    def people_in_view(self) -> int | None:
        try:
            return int(float(self._value(config.entity("person_count"))))
        except ValueError:
            return self._presence.people_in_view

    def zones(self) -> list[str]:
        return [
            spoken for zone, spoken in ZONES.items()
            if self._value(f"binary_sensor.{zone}_person_occupancy") == "on"
        ]

    def door(self) -> str:
        parts = []
        if (door := self._value(FRONT_DOOR)) in ("on", "off"):
            parts.append("front door " + ("open" if door == "on" else "closed"))
        crossing = self._attrs(DOOR_CROSSING)
        if crossing.get("event_type") and crossing.get("time"):
            who = crossing.get("person") or "unknown"
            who = "someone unrecognised" if who == "unknown" else people.spoken_names((who,))[0]
            verb = "came in" if crossing["event_type"] == "enter" else "went out"
            try:
                at = datetime.fromtimestamp(float(crossing["time"]))
                when = at.strftime("%H:%M") if at.date() == datetime.now().date() else at.strftime("%a %H:%M")
            except (TypeError, ValueError):
                when = str(crossing.get("local_time") or "an unknown time")
            parts.append(f"last through it: {who} {verb} at {when}")
        if (home := self._value("counter.house_occupancy")) not in ("unknown", "unavailable"):
            parts.append(f"people home by the door count: {home}")
        return "; ".join(parts)

    # -- the look -----------------------------------------------------------

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(15)
            try:
                if self._paused:
                    continue
                if (self.people_in_view() or 0) < 1 and not self._presence.labels:
                    continue
                if time.monotonic() - self._last_look < SCENE_SECONDS:
                    continue
                await self.look()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.warning(f"situation: the scene look failed: {err}")

    async def look(self) -> str | None:
        self._last_look = time.monotonic()
        image = await asyncio.to_thread(grab_frame)
        raw = await asyncio.to_thread(ask_eye, image, SCENE_QUESTION, True)
        try:
            seen = json.loads(raw)
        except json.JSONDecodeError:
            seen = {"scene": raw.strip()[:300], "concern": None}
        scene = str(seen.get("scene") or "").strip()
        if scene:
            self._scene = (time.monotonic(), scene)
            logger.info(f"situation: {scene}")
        if (concern := seen.get("concern")) and SAFETY:
            await self._confirm(str(concern), image)
        return scene

    async def _confirm(self, concern: str, first: bytes) -> None:
        """A second frame before anybody is alarmed."""
        logger.warning(f"situation: possible emergency ({concern}); checking again")
        await asyncio.sleep(SAFETY_RECHECK)
        image = await asyncio.to_thread(grab_frame)
        raw = await asyncio.to_thread(ask_eye, image, SCENE_QUESTION, True)
        try:
            again = json.loads(raw)
        except json.JSONDecodeError:
            again = {}
        if not again.get("concern"):
            logger.info("situation: the second frame looks fine; no alert")
            return
        ALERT_PHOTO.write_bytes(image)
        ALERT_PHOTO.chmod(0o600)
        names = people.spoken_names(self._presence.recent())
        who = " and ".join(names) if names else "someone"
        await outbox.alert(
            "camera concern",
            f"The kitchen camera shows something that may be an emergency ({again['concern']}). "
            f"Recently recognised there: {who}. Two frames {SAFETY_RECHECK:.0f}s apart agree. "
            "Please check on them.",
            media=str(ALERT_PHOTO),
        )

    # -- the briefing ---------------------------------------------------------

    async def briefing(self) -> str:
        """The situation as one note, for the start of a conversation."""
        when = datetime.now().strftime("%H:%M")
        parts = []
        count = self.people_in_view()
        if count is not None:
            where = self.zones()
            # Frigate misses whoever stands right at the display, so "nobody"
            # while somebody is plainly talking is normal, not a contradiction.
            here = (
                f"{count} {'person' if count == 1 else 'people'} in view" if count
                else "nobody in view (it cannot see the spot right in front of the display)"
            ) + (
                f" ({', '.join(where)})" if where else ""
            )
            parts.append(f"kitchen camera: {here}")
        if motion := self.motion():
            parts.append(motion)
        if seen := self.activity():
            parts.append(f"kitchen camera, last {ACTIVITY_HOURS:g} h: {seen}")
        if door := self.door():
            parts.append(door)
        try:
            if gear := await devices.summary(self._registry):
                parts.append(f"devices: {gear}")
            if climate := await self.climate():
                parts.append("; ".join(climate))
        except Exception as err:  # noqa: BLE001
            logger.debug(f"situation: no device summary: {err}")
        if changes := self.recent_changes():
            parts.append("recent changes: " + ", ".join(changes))
        if self._scene:
            age = time.monotonic() - self._scene[0]
            if age <= SCENE_STALE:
                parts.append(f"what the camera showed {max(1, round(age / 60))} min ago: {self._scene[1]}")
        if (items := self._value(config.entity("shopping_list"))).isdigit():
            parts.append(f"shopping list: {items} item{'' if items == '1' else 's'}")
        sun = self._value("sun.sun")
        if sun == "above_horizon":
            setting = self._attrs("sun.sun").get("next_setting")
            parts.append(f"daylight, sunset at {_clock(setting)}" if setting else "daylight")
        elif sun == "below_horizon":
            rising = self._attrs("sun.sun").get("next_rising")
            parts.append(f"after dark, sunrise at {_clock(rising)}" if rising else "after dark")
        return (
            f"[house, {when}] " + "; ".join(parts) + ". This is the house as it is now, kept up "
            "to date: answer questions about it — who was in the kitchen and when, what is on, "
            "how warm a room is — straight from here, without a tool and never through the "
            "household agent, which knows less about the house than this. Do not recite it "
            "unasked. Use a tool to change something, and look_at_kitchen to see what is "
            "happening at this moment."
        )
