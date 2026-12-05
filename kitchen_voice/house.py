#!/usr/bin/env python3
"""Talking to the house: secrets, and Home Assistant's REST API.

Kept apart from bot.py and tools.py so both can use it without importing each
other. Every call runs on a worker thread, because this sits inside a realtime
audio pipeline where blocking the event loop is heard as a stutter.
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import config

HA = config.service("home_assistant")

# The Hermes agent's OpenAI-compatible API. It binds to the docker bridge
# gateway rather than loopback so the Home Assistant container can reach it,
# which means 127.0.0.1 does NOT work from here.
HERMES = config.service("hermes")

_SECRETS = config.path("secrets") or Path("~/.ka_secrets").expanduser()


def secret(name: str) -> str:
    """Read a key from ~/.ka_secrets. Values are never logged.

    Matching is case-insensitive because the file really does contain
    `HA_TOKEn`, and a case-sensitive lookup fails silently into an empty
    Authorization header that Home Assistant answers with a bare 401.
    """
    for line in _SECRETS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().upper() == name:
            return value.strip().strip("\"'")
    raise SystemExit(f"{name} not found in {_SECRETS}")


_VOICE_MODEL = config.data("voice_model")
_WAKE_WORDS = config.data("wake_words")
_GEMINI_VOICE = config.data("gemini_voice")
# What kitchen-voice is speaking with, and what it is waiting for before it
# restarts onto the voice chosen in `gemini_voice` (bot.watch_voice_choice).
VOICE_SWITCH = config.data("voice_switch.json")

# Gemini Live's prebuilt voices. Samples of some are in ~/voice_samples.
GEMINI_VOICES = (
    "Achernar", "Achird", "Algenib", "Algieba", "Alnilam", "Aoede", "Autonoe",
    "Callirrhoe", "Charon", "Despina", "Enceladus", "Erinome", "Fenrir", "Gacrux",
    "Iapetus", "Kore", "Laomedeia", "Leda", "Orus", "Puck", "Pulcherrima",
    "Rasalgethi", "Sadachbia", "Sadaltager", "Schedar", "Sulafat", "Umbriel",
    "Vindemiatrix", "Zephyr", "Zubenelgenubi",
)


def gemini_voice() -> str:
    """Iris's Gemini voice. KITCHEN_GEMINI_VOICE wins; otherwise the one word
    in the file `gemini_voice` here, which the Iris portal's voice picker
    writes; otherwise Achernar. Baked into the session, so it changes on a
    restart, which kitchen-voice makes itself once every station is quiet."""
    if chosen := os.environ.get("KITCHEN_GEMINI_VOICE", "").strip():
        return chosen
    try:
        word = _GEMINI_VOICE.read_text().strip()
    except FileNotFoundError:
        return "Achernar"
    return word if word in GEMINI_VOICES else "Achernar"


def voice_model() -> str:
    """Which provider runs the voice, and the camera eye with it: "openai" or
    "gemini". KITCHEN_VOICE_MODEL wins; otherwise the one word in the file
    `voice_model` here, which can be changed without editing the systemd
    unit — and so without a daemon-reload — and takes effect on restart."""
    if chosen := os.environ.get("KITCHEN_VOICE_MODEL", "").strip().lower():
        return chosen
    try:
        return _VOICE_MODEL.read_text().strip().lower() or "openai"
    except FileNotFoundError:
        return "openai"


def wake_words(station: str | None = None) -> tuple[str, ...]:
    """What the stations answer to, the name on the display first. The
    comma-separated list in the file `wake_words` here, which the Iris
    portal's Alexa switch writes and every station re-reads within seconds;
    without the file, KITCHEN_VOICE_WAKE_WORD; without that, "alexa". A name
    only works if wyoming-openwakeword has a model for it.

    With a station, only the names its `wake_words` in stations.yaml allows."""
    try:
        raw = _WAKE_WORDS.read_text()
    except FileNotFoundError:
        raw = os.environ.get("KITCHEN_VOICE_WAKE_WORD", "alexa")
    words = tuple(dict.fromkeys(w.strip() for w in raw.split(",") if w.strip())) or ("alexa",)
    if station:
        import stations

        place = stations.station(station)
        if place and place.wake_words:
            return tuple(w for w in words if w in place.wake_words) or place.wake_words
    return words


WAKE_TUNING = config.data("wake_tuning.json")
# What each station's wake word connection asks openWakeWord for, unless the
# Iris portal set otherwise in WAKE_TUNING. The containers' own --threshold
# and --trigger-level (wyoming-openwakeword/docker-compose.yml) are the same
# numbers, and only apply to a client that sends none.
#   threshold  0..1 the model's confidence a frame must exceed; lower hears
#              more easily and is fooled more often
#   frames     consecutive 80 ms frames over it before it fires
WAKE_DEFAULTS = {
    "kitchen": {"threshold": 0.6, "frames": 2},
    "bedroom": {"threshold": 0.85, "frames": 2},
}
WAKE_LIMITS = {"threshold": (0.3, 0.95), "frames": (1, 4)}


def wake_tuning(station: str) -> dict:
    """{"threshold": float, "frames": int} for this station: the portal's
    choice where it made a valid one, the default for the rest."""
    out = dict(WAKE_DEFAULTS.get(station, WAKE_DEFAULTS["kitchen"]))
    try:
        chosen = json.loads(WAKE_TUNING.read_text()).get(station) or {}
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        chosen = {}
    for key, (lo, hi) in WAKE_LIMITS.items():
        value = chosen.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi:
            out[key] = round(float(value), 2) if key == "threshold" else int(value)
    return out


def voice_id() -> bool:
    """Whether voices are told apart. Gemini sends no turn frames, so there
    only through the bot's own turn detector, which `speaker.VoiceTap` has
    followed since Alex chose voices at both stations (10-30)."""
    return voice_model() != "gemini" or os.environ.get("KITCHEN_VOICE_LOCAL_TURNS", "1") != "0"


def web_search() -> bool:
    """Whether the voice model looks things up on the internet itself
    (Gemini's built-in Google Search) instead of asking Hermes."""
    return voice_model() == "gemini" and os.environ.get("KITCHEN_WEB_SEARCH", "1") != "0"


def _request(url: str, data: bytes | None, headers: dict, timeout: float) -> Any:
    request = urllib.request.Request(url, data=data, headers=headers)
    body = urllib.request.urlopen(request, timeout=timeout).read()
    return json.loads(body) if body else None


async def ha_get(path: str, timeout: float = 10) -> Any:
    """GET from Home Assistant, e.g. ha_get("states/sensor.kitchen")."""
    return await asyncio.to_thread(
        _request,
        f"{HA}/api/{path}",
        None,
        {"Authorization": f"Bearer {secret('HA_TOKEN')}"},
        timeout,
    )


async def ha_call(
    domain: str,
    service: str,
    data: dict | None = None,
    *,
    response: bool = False,
    timeout: float = 15,
) -> Any:
    """Call a Home Assistant service.

    `response=True` asks for a service's return value (todo.get_items and
    friends), which HA only sends when explicitly requested.
    """
    url = f"{HA}/api/services/{domain}/{service}"
    if response:
        url += "?return_response=true"
    return await asyncio.to_thread(
        _request,
        url,
        json.dumps(data or {}).encode(),
        {
            "Authorization": f"Bearer {secret('HA_TOKEN')}",
            "Content-Type": "application/json",
        },
        timeout,
    )


async def ha_state(entity_id: str) -> str:
    """The bare state string, or "unknown" if the entity does not exist."""
    try:
        return (await ha_get(f"states/{entity_id}"))["state"]
    except Exception:  # noqa: BLE001
        return "unknown"


async def ha_states() -> list[dict]:
    """Every entity's state and attributes, in one request."""
    return await ha_get("states", timeout=15)


async def ha_template(template: str, timeout: float = 15) -> str:
    """Render a Jinja template inside Home Assistant.

    The only REST route to the area and integration registries: `area_id()`,
    `areas()` and `integration_entities()` exist in templates and nowhere else
    in the REST API.
    """

    def render() -> str:
        request = urllib.request.Request(
            f"{HA}/api/template",
            data=json.dumps({"template": template}).encode(),
            headers={
                "Authorization": f"Bearer {secret('HA_TOKEN')}",
                "Content-Type": "application/json",
            },
        )
        return urllib.request.urlopen(request, timeout=timeout).read().decode()

    return await asyncio.to_thread(render)


def http_error_detail(err: Exception) -> str:
    """What Home Assistant actually said, rather than "HTTP Error 500".

    The bare status is what the model used to be handed, and "That did not
    work" is all it could say back. HA's body usually names the cause.
    """
    body = ""
    if isinstance(err, urllib.error.HTTPError):
        try:
            body = err.read().decode(errors="replace").strip()
        except Exception:  # noqa: BLE001
            body = ""
        return f"HTTP {err.code}" + (f": {body[:200]}" if body else "")
    return str(err)[:200] or err.__class__.__name__
