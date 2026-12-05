"""Where this household's settings are, and what they say.

Everything that differs from one house to the next lives in one folder outside
the code, so updating the code never touches it:

    ~/.config/iris/          (or $IRIS_CONFIG)
        household.yaml       services, Home Assistant entities, televisions, paths
        people.yaml          who lives here
        stations.yaml        the displays Iris is spoken to through
        access.yaml          who may control which rooms
        never_remember.txt   names whose faces are never filed

Each has a *.example.* beside the code to copy from. A file not yet in the
folder is read from beside the code, where they all lived before.

The databases, voice profiles and wake-word takes Iris builds up are data,
not settings: they stay beside the code unless $IRIS_DATA names a folder.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CODE = Path(__file__).resolve().parent
FOLDER = Path(os.environ.get("IRIS_CONFIG", "~/.config/iris")).expanduser()
DATA = Path(os.environ.get("IRIS_DATA", CODE)).expanduser()

# What household.yaml says when it says nothing: the services on their usual
# ports on this machine, and the entity ids Home Assistant would generate.
DEFAULTS: dict[str, Any] = {
    "place": {
        "city": "", "country": "", "local_name": "", "demonym": "", "language": "", "misheard": "",
        "emergency_number": "",
    },
    "services": {
        "home_assistant": "http://127.0.0.1:8123",
        "frigate": "http://127.0.0.1:5000",
        "rtsp_relay": "127.0.0.1:8554",
        "hermes": "http://127.0.0.1:8642",
        "whatsapp_bridge": "http://127.0.0.1:3000",
        "hermes_channels": "~/.hermes/channel_directory.json",
    },
    "cameras": {
        "kitchen": "kitchen",
        "kitchen_stream": "kitchen_sub",
        "kitchen_model": "",
        "kitchen_address": "",
        "private": "",
        "private_room": "",
    },
    "entities": {
        "person_count": "sensor.kitchen_person_count",
        "present_ids": "input_text.kitchen_present_ids",
        "occupancy": "binary_sensor.kitchen_all_occupancy",
        "house_occupancy": "counter.house_occupancy",
        "motion": "binary_sensor.kitchen_motion",
        "camera": "camera.kitchen",
        "front_door": "binary_sensor.front_door",
        "front_door_crossing": "sensor.front_door_last_crossing",
        "shopping_list": "todo.shopping_list",
        "sunset": "sensor.sun_next_setting",
        "notify_phone": "",
        "notify_email": "",
    },
    "televisions": {},
    "paths": {
        "secrets": "~/.ka_secrets",
        "adb": "adb",
        "play_on_tv": "play-on-tv",
        "ha_www": "",
        "wake_trainer": "",
    },
    "server": {"name": "", "address": ""},
}


def file(name: str) -> Path:
    """A settings file: in the folder if it is there, else beside the code."""
    mine = FOLDER / name
    return mine if mine.exists() or not (CODE / name).exists() else CODE / name


def data(name: str) -> Path:
    return DATA / name


def _merge(base: dict, mine: dict) -> dict:
    out = dict(base)
    for key, value in (mine or {}).items():
        out[key] = _merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return out


@lru_cache(maxsize=1)
def household() -> dict[str, Any]:
    try:
        mine = yaml.safe_load(file("household.yaml").read_text()) or {}
    except FileNotFoundError:
        mine = {}
    return _merge(DEFAULTS, mine)


def setting(section: str, key: str) -> Any:
    return household()[section].get(key, DEFAULTS.get(section, {}).get(key))


def service(key: str) -> str:
    return str(setting("services", key) or "").rstrip("/")


def entity(key: str) -> str:
    return str(setting("entities", key) or "")


def camera(key: str) -> str:
    return str(setting("cameras", key) or "")


def path(key: str) -> Path | None:
    value = setting("paths", key)
    return Path(str(value)).expanduser() if value else None


def televisions() -> dict[str, dict[str, Any]]:
    return dict(household().get("televisions") or {})


def place() -> dict[str, str]:
    return {k: str(v or "") for k, v in household()["place"].items()}


def city() -> str:
    """How the house's clock is named: "Turin" in "Turin time"."""
    return place()["city"] or "local"
