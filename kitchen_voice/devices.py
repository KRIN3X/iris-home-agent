#!/usr/bin/env python3
"""The house's devices, by room, and who may switch them.

The first version of the assistant had one hard-coded television, described
to the model as "the living room Bravia". Home Assistant has it in the
upstairs bedroom; the kitchen's own set is the Android TV. So "turn off the TV
in the kitchen" went to a television two floors away, which was switched off
and unreachable, and the only thing the model could say was "That did not
work."

Everything here is read from Home Assistant's own area registry instead, so a
device added to a room is controllable from the next refresh, under that
room's rules, with no edit to this file.

Two rules shape it:

**Narrow verbs, not a service escape hatch.** A spoken sentence is untrusted
input from an open microphone. The model picks a device and one of a short
list of actions; it never names a Home Assistant service. Locks, alarms and
the camera's own switches are not on the list at all.

**Rooms are gated by who is speaking** (`access.yaml`). The owner may control
everything; anyone else only the shared rooms. "Anyone else" includes the
case where the assistant cannot tell who is talking, which is the case that
matters: a voice it cannot place does not get into Alex's bedroom.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from loguru import logger

import config
import videos
from house import ha_call, ha_get, ha_states, ha_template, http_error_detail

POLICY = Path(os.environ.get("KITCHEN_ACCESS", config.file("access.yaml")))

# The room the assistant is in when nobody says otherwise. Each session passes
# its own station's area as `here`; an unqualified "the TV" means the one there.
HERE = os.environ.get("KITCHEN_ROOM", "kitchen")

# Words for "the room I am talking to you in". What they name depends on the
# device that heard them, so they are not aliases in access.yaml.
HERE_WORDS = ("here", "in here", "this room", "qui", "qua", "in questa stanza", "questa stanza")

# How long the registry is trusted before it is read again. Areas change
# rarely; states are re-read for the device actually being controlled.
REFRESH_SECONDS = float(os.environ.get("KITCHEN_DEVICES_REFRESH", "60"))

# How long to wait after a command before reading the result back. Long
# enough for a TV to report "on", short enough not to be noticed.
SETTLE_SECONDS = float(os.environ.get("KITCHEN_DEVICES_SETTLE", "1.5"))

# No input_boolean: in this house those are automation internals
# (occupancy_initialized, kitchen_exit_pending), not things anyone switches.
# No lock or alarm_control_panel: not by voice, from an open microphone.
CONTROLLABLE = (
    "light", "switch", "fan", "media_player", "climate", "cover",
    "humidifier", "vacuum",
)

# Readings worth reporting as "conditions", by device class.
READINGS = {
    "temperature": "temperature_c",
    "humidity": "humidity_percent",
    "carbon_dioxide": "co2_ppm",
    "pm25": "pm25",
}

# Actions per domain, and the Home Assistant call each one becomes. `value`
# is filled in by `_service_for`.
ACTIONS: dict[str, set[str]] = {
    "light": {"turn_on", "turn_off", "toggle", "set_brightness"},
    "switch": {"turn_on", "turn_off", "toggle"},
    "fan": {"turn_on", "turn_off", "toggle", "set_speed"},
    "humidifier": {"turn_on", "turn_off", "toggle"},
    "media_player": {
        "turn_on", "turn_off", "toggle", "volume_up", "volume_down", "set_volume",
        "mute", "unmute", "play", "pause", "stop", "next", "previous",
    },
    "climate": {"turn_on", "turn_off", "set_temperature"},
    "cover": {"open", "close", "stop"},
    "vacuum": {"start", "stop", "return_home"},
}
CHANNEL_ACTIONS = ("channel_up", "channel_down", "live_tv", "tune")
CAST_ACTIONS = ("play_video", "open_website")

# What the televisions can do beyond Home Assistant's media_player. Channels:
# the kitchen's Android TV through its ADB scripts, the Bravia through its
# remote's IRCC buttons. Videos and web pages: cast with Hermes's play-on-tv
# (catt over Chromecast built-in), by the TV's name in its registry; `adb` is
# the kitchen set's own way to open a YouTube link when casting fails.
TVS: dict[str, dict] = {
    entity: {"cast": str(tv.get("cast") or entity.split(".", 1)[1]), "adb": bool(tv.get("adb"))}
    for entity, tv in config.televisions().items()
}
# A video search made only of these names nothing: on 2026-11-29 Gemini
# searched "trailer italiano film al cinema stasera Torino" before choosing a film.
VAGUE = set(
    "a al alla allo ai agli al the of di del della dello dei degli in a on for per da "
    "trailer trailers teaser video film films movie movies cinema cinemas sala sale "
    "italiano italiana ita english stasera oggi tonight today domani nuovo nuovi new "
    "ufficiale official uscita uscite 2025 2026 2027 un uno una "
    "azione d'azione action commedia comedy horror thriller animazione d'animazione "
    "animated drammatico drama fantascienza romantico family famiglia bello".split()
) | {w.lower() for w in (config.place()["city"], config.place()["local_name"]) if w}
PLAY_ON_TV = Path(os.environ.get("KITCHEN_PLAY_ON_TV", config.path("play_on_tv") or "play-on-tv"))
CAST_SECONDS = float(os.environ.get("KITCHEN_CAST_TIMEOUT", "45"))
ALL_ACTIONS = sorted(set().union(*ACTIONS.values(), CHANNEL_ACTIONS, CAST_ACTIONS))

# Abilities in words, in the order they are worth hearing.
PLAIN = (
    ("turn_on", "on and off"),
    ("set_brightness", "brightness"),
    ("set_volume", "volume and mute"),
    ("play", "play and pause"),
    ("tune", "channels"),
    ("play_video", "a YouTube video, found by search or link"),
    ("open_website", "a web page"),
    ("set_temperature", "temperature"),
    ("set_speed", "speed"),
    ("open", "open and close"),
    ("return_home", "start and send home"),
)

# Spoken kinds of thing, so "the telly" finds a media player whose
# friendly name is "Android TV 192.168.1.104".
KINDS = {
    "media_player": (
        "tv", "telly", "television", "televisione", "tele", "tivù", "tivu",
        "bravia", "android tv", "music", "speaker", "musica",
    ),
    "light": ("light", "lights", "lamp", "luce", "luci", "lampada", "lampadario"),
    "fan": ("fan", "ventilatore"),
    "climate": ("heating", "thermostat", "radiator", "riscaldamento", "termostato", "condizionatore", "air conditioning", "ac"),
    "cover": ("blind", "blinds", "shutter", "shutters", "tapparella", "tapparelle", "tenda", "tende"),
    "humidifier": ("humidifier", "umidificatore", "dehumidifier", "deumidificatore"),
    "vacuum": ("vacuum", "robot", "aspirapolvere"),
}


def fold(text: str) -> str:
    bare = unicodedata.normalize("NFD", (text or "").lower())
    bare = "".join(c for c in bare if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", bare.replace("’", "'")).split())


# --------------------------------------------------------------------------
# the policy
# --------------------------------------------------------------------------


@dataclass
class Policy:
    owner: str = ""
    shared: tuple[str, ...] = ("kitchen",)
    names: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    device_names: dict[str, str] = field(default_factory=dict)

    def room_name(self, area: str | None) -> str:
        if not area:
            return "no particular room"
        return self.names.get(area, area.replace("_", " "))

    def allowed(self, area: str | None, who: str | None) -> bool:
        """Whether `who` may control a device in `area`.

        `who` is a face label, or None when the speaker is not known. None is
        treated exactly like a stranger, never like the owner.
        """
        if who and who == self.owner:
            return True
        return bool(area) and area in self.shared

    def room_from_text(self, text: str, here: str | None = None) -> str | None:
        """The area a phrase like "upstairs" or "in Alex's room" names.

        "here" is `here`, the area of the device that heard it."""
        spoken = f" {fold(text)} "
        best, length = None, 0
        candidates = [(area, (*names, area.replace("_", " "), self.names.get(area, "")))
                      for area, names in self.aliases.items()]
        if here:
            candidates.append((here, HERE_WORDS))
        for area, names in candidates:
            for name in names:
                name = fold(name)
                if name and f" {name} " in spoken and len(name) > length:
                    best, length = area, len(name)
        return best


_policy_cache: tuple[tuple | None, Policy] = (None, Policy())


def policy(path: Path | None = None) -> Policy:
    """The access policy, re-read whenever the file changes.

    A file that cannot be read keeps the last good policy, and with no good
    policy at all the default is the strict one: the kitchen only for anyone
    but the owner.
    """
    global _policy_cache
    path = path or POLICY
    try:
        info = path.stat()
        key = (str(path), info.st_mtime_ns, info.st_size)
    except OSError:
        return _policy_cache[1]
    if key == _policy_cache[0]:
        return _policy_cache[1]
    try:
        raw = yaml.safe_load(path.read_text()) or {}
        aliases = {
            str(area): tuple(str(a) for a in (names or []))
            for area, names in (raw.get("room_aliases") or {}).items()
        }
        loaded = Policy(
            owner=str(raw.get("owner") or ""),
            shared=tuple(str(a) for a in (raw.get("shared_rooms") or ["kitchen"])),
            names={str(k): str(v) for k, v in (raw.get("room_names") or {}).items()},
            aliases=aliases,
            device_names={str(k): str(v) for k, v in (raw.get("device_names") or {}).items()},
        )
        _policy_cache = (key, loaded)
        logger.info(
            f"{path.name}: owner {loaded.owner}; shared rooms {', '.join(loaded.shared)}"
        )
    except Exception as err:  # noqa: BLE001
        logger.warning(f"{path.name} could not be read, keeping the previous policy: {err}")
        _policy_cache = (key, _policy_cache[1])
    return _policy_cache[1]


# --------------------------------------------------------------------------
# the registry
# --------------------------------------------------------------------------


@dataclass
class Device:
    entity_id: str
    name: str
    area: str | None
    state: str
    attributes: dict = field(default_factory=dict)
    also: str = ""  # Home Assistant's own friendly name, when `name` is a spoken one

    @property
    def domain(self) -> str:
        return self.entity_id.split(".", 1)[0]

    @property
    def reachable(self) -> bool:
        return self.state not in ("unavailable", "unknown")

    def spoken(self, rules: Policy) -> dict:
        out = {
            "id": self.entity_id,
            "name": self.name,
            "room": rules.room_name(self.area),
            "state": self.state if self.reachable else "not reachable",
            "can": abilities(self),
        }
        if self.domain == "media_player" and self.state not in ("off", "unavailable", "standby"):
            for key in ("source", "app_name", "media_title"):
                if value := self.attributes.get(key):
                    out[key] = value
            if (volume := self.attributes.get("volume_level")) is not None:
                out["volume_percent"] = round(float(volume) * 100)
        if self.domain == "light" and (b := self.attributes.get("brightness")) is not None:
            out["brightness_percent"] = round(int(b) / 2.55)
        if self.domain == "climate":
            for key in ("current_temperature", "temperature", "hvac_action"):
                if (value := self.attributes.get(key)) is not None:
                    out[key] = value
        return out


def abilities(device: Device) -> list[str]:
    """Every action `control` can take on this device."""
    can = set(ACTIONS.get(device.domain, ()))
    if device.entity_id in TVS:
        can |= {*CHANNEL_ACTIONS, *CAST_ACTIONS}
    return sorted(can)


def plainly(device: Device) -> str:
    can = abilities(device)
    return ", ".join(words for action, words in PLAIN if action in can) or "on and off"


# Areas for every entity worth knowing about, in one template. The Frigate
# integration's switches (detect, recordings, snapshots...) are left out on
# purpose: "turn it all off" must never be able to switch the camera off.
# Music Assistant's players are left out too: they belong to the music tools,
# which know to wait for the conversation to end before anything is heard.
_REGISTRY_TEMPLATE = """
{%- set ns = namespace(items=[]) -%}
{%- set skip = integration_entities('frigate') + integration_entities('music_assistant') -%}
{%- for s in states if (s.domain in DOMAINS or (s.domain == 'sensor' and s.attributes.device_class in CLASSES)) and s.entity_id not in skip -%}
{%- set ns.items = ns.items + [[s.entity_id, area_id(s.entity_id)]] -%}
{%- endfor -%}
{{ ns.items | tojson }}
"""


def _excluded(entity_id: str) -> bool:
    patterns = os.environ.get("KITCHEN_DEVICE_EXCLUDE", "")
    return any(
        re.fullmatch(p.strip().replace("*", ".*"), entity_id)
        for p in patterns.split(",")
        if p.strip()
    )


class Registry:
    """Devices by room, refreshed from Home Assistant in the background."""

    def __init__(self, loader=None) -> None:
        # `loader` returns (areas_by_entity, states) and exists for the tests.
        self._loader = loader or self._load_from_ha
        self._devices: dict[str, Device] = {}
        self._sensors: dict[str, Device] = {}
        self._loaded_at = 0.0
        self._lock = asyncio.Lock()

    async def _load_from_ha(self) -> tuple[dict[str, str | None], list[dict]]:
        template = _REGISTRY_TEMPLATE.replace("DOMAINS", json.dumps(list(CONTROLLABLE))).replace(
            "CLASSES", json.dumps(list(READINGS))
        )
        rendered, states = await asyncio.gather(ha_template(template), ha_states())
        return dict(json.loads(rendered)), states

    async def refresh(self, force: bool = False) -> None:
        async with self._lock:
            if not force and time.monotonic() - self._loaded_at < REFRESH_SECONDS and self._devices:
                return
            areas, states = await self._loader()
            devices, sensors = {}, {}
            spoken = policy().device_names
            for state in states:
                entity_id = state["entity_id"]
                if entity_id not in areas or _excluded(entity_id):
                    continue
                attributes = state.get("attributes") or {}
                friendly = str(attributes.get("friendly_name") or entity_id)
                device = Device(
                    entity_id=entity_id,
                    name=spoken.get(entity_id, friendly),
                    area=areas.get(entity_id),
                    state=str(state.get("state")),
                    attributes=attributes,
                    also=friendly,
                )
                (sensors if device.domain == "sensor" else devices)[entity_id] = device
            self._devices, self._sensors = devices, sensors
            self._loaded_at = time.monotonic()

    async def devices(self) -> list[Device]:
        try:
            await self.refresh()
        except Exception as err:  # noqa: BLE001
            # The last good registry is far more useful than none at all.
            logger.warning(f"could not refresh the device registry: {err}")
        return list(self._devices.values())

    def known(self) -> list[Device]:
        """The devices as last loaded, without asking Home Assistant."""
        return list(self._devices.values())

    async def sensors(self) -> list[Device]:
        await self.devices()
        return list(self._sensors.values())

    async def current(self, device: Device) -> Device:
        """The same device with its state read just now."""
        try:
            state = await ha_get(f"states/{device.entity_id}")
        except Exception:  # noqa: BLE001
            return device
        fresh = Device(
            entity_id=device.entity_id,
            name=device.name,
            area=device.area,
            state=str(state.get("state")),
            attributes=state.get("attributes") or {},
            also=device.also,
        )
        self._devices[device.entity_id] = fresh
        return fresh

    # -- finding the device that was meant --------------------------------

    async def resolve(
        self, query: str, room: str = "", here: str = HERE
    ) -> tuple[Device | None, dict | None]:
        """The device a spoken description means, or an error to hand back.

        Errors are written for the model: they say what exists, so it can ask
        a useful question instead of guessing.
        """
        rules = policy()
        devices = await self.devices()
        if not devices:
            return None, {"error": "Home Assistant is not answering, so I cannot reach any device."}
        by_id = {d.entity_id: d for d in devices}
        if query in by_id:
            return by_id[query], None

        area = rules.room_from_text(room, here) if room else None
        if room and not area:
            known = {d.area for d in devices if d.area}
            if fold(room).replace(" ", "_") in known:
                area = fold(room).replace(" ", "_")
        if not area:
            area = rules.room_from_text(query, here)

        spoken = f" {fold(query)} "
        kind = next(
            (domain for domain, words in KINDS.items() if any(f" {w} " in spoken for w in words)),
            None,
        )
        # The kind words are not name words: "the light" must not prefer the
        # kitchen's because it happens to be called "Kitchen light", over the
        # one in the room the person is standing in.
        generic = {fold(w) for words in KINDS.values() for w in words}
        words = {w for w in fold(query).split() if len(w) > 2 and w not in generic}

        def score(device: Device) -> int:
            total = 0
            if kind and device.domain == kind:
                total += 4
            elif kind:
                return -1
            if area:
                if device.area != area:
                    return -1
                total += 3
            name = fold(f"{device.name} {device.also}")
            total += sum(1 for w in words if w in name)
            return total

        scored = sorted(((score(d), d) for d in devices), key=lambda p: -p[0])
        scored = [(s, d) for s, d in scored if s > 0]
        if not scored:
            where = f" in {rules.room_name(area)}" if area else ""
            return None, {
                "error": f"There is no {kind.replace('_', ' ') if kind else 'device'} like that{where}.",
                "devices": [d.spoken(rules) for d in devices],
            }
        best = scored[0][0]
        top = [d for s, d in scored if s == best]
        if len(top) > 1 and not area:
            # An unqualified "the TV" means the one in the room the assistant
            # is standing in.
            local = [d for d in top if d.area == here]
            if len(local) == 1:
                return local[0], None
        if len(top) > 1:
            return None, {
                "error": "More than one device matches; ask which one.",
                "candidates": [d.spoken(rules) for d in top],
            }
        return top[0], None


def _service_for(device: Device, action: str, value: float | None) -> tuple[str, str, dict] | dict:
    domain, entity = device.domain, {"entity_id": device.entity_id}
    if action not in ACTIONS.get(domain, ()):
        return {"error": f"{device.name} cannot '{action}'.", "can_do": abilities(device)}
    simple = {
        "turn_on": (domain, "turn_on", entity),
        "turn_off": (domain, "turn_off", entity),
        "toggle": (domain, "toggle", entity),
    }
    if action in simple:
        return simple[action]
    needs_value = {"set_brightness", "set_volume", "set_temperature", "set_speed"}
    if action in needs_value and value is None:
        return {"error": f"'{action}' needs a value."}
    if action == "set_brightness":
        return "light", "turn_on", {**entity, "brightness_pct": max(1, min(100, round(value)))}
    if action == "set_speed":
        return "fan", "set_percentage", {**entity, "percentage": max(0, min(100, round(value)))}
    if action == "set_temperature":
        if not 5 <= value <= 30:
            return {"error": "That temperature is outside 5 to 30 degrees."}
        return "climate", "set_temperature", {**entity, "temperature": value}
    if action == "set_volume":
        # Anything above 1 is a percentage, which is how people say it.
        level = value / 100 if value > 1 else value
        return "media_player", "volume_set", {**entity, "volume_level": max(0.0, min(1.0, level))}
    media = {
        "volume_up": ("volume_up", {}),
        "volume_down": ("volume_down", {}),
        "mute": ("volume_mute", {"is_volume_muted": True}),
        "unmute": ("volume_mute", {"is_volume_muted": False}),
        "play": ("media_play", {}),
        "pause": ("media_pause", {}),
        "stop": ("media_stop", {}),
        "next": ("media_next_track", {}),
        "previous": ("media_previous_track", {}),
    }
    if domain == "media_player" and action in media:
        service, extra = media[action]
        return "media_player", service, {**entity, **extra}
    if domain == "cover":
        return "cover", {"open": "open_cover", "close": "close_cover", "stop": "stop_cover"}[action], entity
    if domain == "vacuum":
        return "vacuum", action, entity
    return {"error": f"'{action}' is not supported for {device.name}."}


def refusal(device: Device, rules: Policy, who: str | None, spoken_name: str | None) -> dict:
    """What the model is told when someone may not use a device.

    Says why, so the reply can be honest and short, and never hints at how
    to get round it beyond the true answer: ask Alex.
    """
    owner = rules.owner
    if who:
        why = f"{spoken_name or who} may not control devices in {rules.room_name(device.area)}"
    else:
        why = (
            f"I could not tell who is speaking, and only {owner} may control "
            f"devices in {rules.room_name(device.area)}"
        )
    return {
        "refused": True,
        "device": device.name,
        "room": rules.room_name(device.area),
        "reason": why + f". Devices there are {owner}'s to control; anyone may use those in "
        + " and ".join(rules.room_name(a) for a in rules.shared)
        + ".",
    }


async def control(
    registry: Registry,
    device_query: str,
    action: str,
    value: float | None = None,
    room: str = "",
    who: str | None = None,
    spoken_name: str | None = None,
    here: str = HERE,
    what: str = "",
) -> dict:
    """Do one thing to one device, if the person speaking may. `what` is the
    video or web page for play_video and open_website."""
    rules = policy()
    device, problem = await registry.resolve(device_query, room, here)
    if problem:
        return problem
    assert device is not None

    if not rules.allowed(device.area, who):
        logger.info(
            f"refused {action} on {device.entity_id} ({device.area}) for "
            f"{who or 'an unidentified speaker'}"
        )
        return refusal(device, rules, who, spoken_name)
    if action not in abilities(device):
        return {"error": f"{device.name} cannot '{action}'.", "can_do": abilities(device)}
    if action in CHANNEL_ACTIONS:
        return await _channel(registry, device, action, None if value is None else int(value), who)
    if action in CAST_ACTIONS:
        return await _cast(registry, device, action, what, who)

    planned = _service_for(device, action, value)
    if isinstance(planned, dict):
        return planned
    domain, service, data = planned

    device = await registry.current(device)
    where = rules.room_name(device.area)
    if not device.reachable:
        if action == "turn_off":
            # An Android TV switched off at the set drops off the network and
            # shows as unavailable, which for "turn it off" is the result.
            return {"ok": True, "device": device.name, "room": where, "state": "off (not reachable)"}
        return {
            "error": (
                f"{device.name} in {where} is not reachable — it is probably switched off "
                "at the set or the wall, or off the network, so it cannot be controlled from here."
            )
        }
    if action == "turn_off" and device.state in ("off", "standby"):
        return {"ok": True, "device": device.name, "room": where, "state": "already off"}
    if action == "turn_on" and device.state == "on" and device.domain != "media_player":
        return {"ok": True, "device": device.name, "room": where, "state": "already on"}

    try:
        await ha_call(domain, service, data)
    except Exception as err:  # noqa: BLE001
        detail = http_error_detail(err)
        logger.warning(f"{domain}.{service} on {device.entity_id} failed: {detail}")
        return {
            "error": f"{device.name} in {where} did not respond ({detail}).",
        }
    before = device.state
    after = device
    # Power changes are slow on televisions (the Bravia takes 4-6 s to report
    # "on"), and reading the state back too early reports the old one as
    # though the command had failed. So poll until it moves, within reason.
    expect_change = action in ("turn_on", "turn_off", "toggle", "open", "close")
    deadline = time.monotonic() + (SETTLE_SECONDS * 5 if expect_change else SETTLE_SECONDS)
    while True:
        await asyncio.sleep(SETTLE_SECONDS if not expect_change else 1.0)
        after = await registry.current(device)
        if not expect_change or after.state != before or time.monotonic() >= deadline:
            break
    volume = _volume(after) if action in VOLUME_ACTIONS else None
    if action == "set_volume":
        # The Bravia reports a new level a second or two after taking it.
        wanted = round(float(data["volume_level"]) * 100)
        deadline = time.monotonic() + SETTLE_SECONDS * 3
        while (volume is None or abs(volume - wanted) > 2) and time.monotonic() < deadline:
            await asyncio.sleep(SETTLE_SECONDS / 2)
            after = await registry.current(device)
            volume = _volume(after)
    logger.info(
        f"device: {action} {device.entity_id} for {who or 'unidentified'} -> {after.state}"
        + (f", volume {volume}%" if volume is not None else "")
    )
    result = {"ok": True, "device": device.name, "room": where, "action": action, "state": after.state}
    if expect_change and after.state == before:
        result["note"] = "The command was sent but the state has not changed yet; it may still be switching."
    if action in VOLUME_ACTIONS:
        # On 2026-11-19 she was asked for 40% and pressed volume_down five
        # times, a point each, saying it was done every time: the result
        # never said where the volume had got to.
        result["volume_percent"] = volume
        if action == "set_volume" and (volume is None or abs(volume - wanted) > 2):
            result["ok"] = False
            result["note"] = (
                f"Asked for {wanted}%, but the set reports "
                + (f"{volume}%" if volume is not None else "no volume")
                + ". Say so; do not say it is done."
            )
        elif action in ("volume_up", "volume_down"):
            result["note"] = (
                f"One small step, to {volume}%. For a level they named, use set_volume."
                if volume is not None else "One small step."
            )
    return result


VOLUME_ACTIONS = ("volume_up", "volume_down", "set_volume")


def _volume(device: Device) -> int | None:
    level = device.attributes.get("volume_level")
    return round(float(level) * 100) if level is not None else None


# Changing channel is not something Home Assistant's media_player can do on
# either set. The kitchen's Android TV has ADB scripts already written for it;
# the Bravia takes its own remote's IRCC button names.
CHANNEL_SCRIPTS = {
    entity: dict(tv["channel_scripts"])
    for entity, tv in config.televisions().items() if tv.get("channel_scripts")
}
IRCC = {"channel_up": ["ChannelUp"], "channel_down": ["ChannelDown"], "live_tv": ["Tv"]}


async def _channel(registry: Registry, device: Device, action: str, number: int | None, who: str | None) -> dict:
    if action == "tune" and number is None:
        return {"error": "Which channel? Pass the number as value."}
    device = await registry.current(device)
    where = policy().room_name(device.area)
    if not device.reachable or device.state in ("off", "standby"):
        return {"error": f"{device.name} in {where} is off; turn it on first."}

    try:
        if scripts := CHANNEL_SCRIPTS.get(device.entity_id):
            data = {"channel": int(number)} if action == "tune" else {}
            await ha_call("script", scripts[action], data)
        else:
            remote = "remote." + device.entity_id.split(".", 1)[1]
            if action == "tune":
                commands = [f"Num{d}" for d in str(int(number))]
            else:
                commands = IRCC[action]
            await ha_call(
                "remote", "send_command",
                {"entity_id": remote, "command": commands, "delay_secs": 0.4},
            )
    except Exception as err:  # noqa: BLE001
        detail = http_error_detail(err)
        logger.warning(f"channel {action} on {device.entity_id} failed: {detail}")
        return {"error": f"{device.name} in {where} did not respond ({detail})."}
    logger.info(f"device: {action} {number or ''} on {device.entity_id} for {who or 'unidentified'}")
    out = {"ok": True, "device": device.name, "room": where, "action": action}
    if action == "tune":
        out["channel"] = int(number)
    return out


async def _play_on_tv(tv: str, *args: str) -> tuple[bool, str]:
    """Run play-on-tv for one named TV: whether it worked, and its last word."""
    try:
        proc = await asyncio.create_subprocess_exec(
            str(PLAY_ON_TV), "--tv", tv, *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(proc.communicate(), CAST_SECONDS)
    except asyncio.TimeoutError:
        proc.kill()
        return False, "it did not answer in time"
    except OSError as err:
        return False, str(err)
    lines = [line for line in (err + out).decode(errors="replace").splitlines() if line.strip()]
    return proc.returncode == 0, (lines[-1].strip() if lines else f"exit {proc.returncode}")


async def _cast(registry: Registry, device: Device, action: str, what: str, who: str | None) -> dict:
    """A YouTube video or a web page on a television."""
    tv = TVS[device.entity_id]
    where = policy().room_name(device.area)
    what = (what or "").strip()
    if not what:
        return {"error": f"{action} needs what: the video to search for, or the link."}
    video = None
    if action == "open_website":
        url = what if re.match(r"https?://", what) else f"https://{what}"
        if not re.fullmatch(r"https?://[^\s/]+\.[^\s]+", url):
            return {"error": f"{what!r} is not a web address."}
        args = ("--site", url)
    else:
        if re.fullmatch(r"https?://\S+", what):
            url = what
        elif not set(fold(what).split()) - VAGUE:
            return {"error": (
                f"{what!r} is no particular video. Find which one first (for a film, search "
                "what is on), then pass its title."
            )}
        else:
            try:
                found = await asyncio.to_thread(videos.search, what)
            except Exception as err:  # noqa: BLE001
                return {"error": f"YouTube could not be searched ({http_error_detail(err)})."}
            if not found:
                return {"error": f"Nothing was found on YouTube for {what!r}."}
            video = found[0]
            url = f"https://www.youtube.com/watch?v={video['id']}"
        args = (url,)

    device = await registry.current(device)
    if device.state in ("off", "standby"):
        try:
            await ha_call("media_player", "turn_on", {"entity_id": device.entity_id})
            await asyncio.sleep(SETTLE_SECONDS * 2)
        except Exception as err:  # noqa: BLE001
            logger.warning(f"could not wake {device.entity_id} to cast: {http_error_detail(err)}")
    ok, said = await _play_on_tv(tv["cast"], *args)
    youtube = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not ok and tv.get("adb") and youtube and device.reachable:
        logger.info(f"cast to {tv['cast']} failed ({said}); opening it over ADB")
        try:
            await ha_call("androidtv", "adb_command", {
                "entity_id": device.entity_id,
                "command": f"am start -a android.intent.action.VIEW -d https://www.youtube.com/watch?v={youtube[1]}",
            })
            ok = True
        except Exception as err:  # noqa: BLE001
            said = http_error_detail(err)
    if not ok:
        logger.warning(f"{action} on {device.entity_id} failed: {said}")
        if not device.reachable:
            return {"error": (
                f"{device.name} in {where} is switched off at the set, so it cannot be reached: "
                "ask them to switch it on with its remote, then try again."
            )}
        return {"error": f"{device.name} in {where} would not show it ({said})."}
    logger.info(f"device: {action} {url} on {device.entity_id} for {who or 'unidentified'}")
    out = {"ok": True, "device": device.name, "room": where, "action": action}
    if video:
        out |= {"playing": video["title"], "from": video["channel"], "length": video["length"]}
    out["tell_them"] = "Say in a few words what is on; never read out a link."
    return out


async def summary(registry: Registry, max_items: int = 8) -> str:
    """One line on the devices worth mentioning, for the situation briefing."""
    rules = policy()
    parts = []
    for device in await registry.devices():
        if device.domain != "media_player" and device.state not in ("on", "open", "heat", "cool"):
            continue
        state = device.state if device.reachable else "not reachable"
        extra = ""
        if device.domain == "media_player" and device.state in ("on", "playing", "paused"):
            what = [
                device.attributes.get(key) for key in ("media_title", "app_name", "source")
                if device.attributes.get(key)
            ]
            extra = f" ({', '.join(dict.fromkeys(what))})" if what else ""
        parts.append(f"{device.name} in {rules.room_name(device.area)}: {state}{extra}")
    return "; ".join(parts[:max_items])
