"""The household's people as Iris's instructions and tools name them.

Who owns the house is access.yaml's `owner`. The rest is household.yaml's
`roles`: the elderly person Iris looks after, if any, somebody else in the
house for the examples, the owner's nickname, and everyone's pronouns.
Read once, when the code starts: a change here needs a restart.
"""

from __future__ import annotations

import re

import yaml

import config


def _yaml(name: str) -> dict:
    try:
        return yaml.safe_load(config.file(name).read_text()) or {}
    except FileNotFoundError:
        return {}


_ACCESS = _yaml("access.yaml")
_STATIONS = _yaml("stations.yaml")
_PEOPLE = _yaml("people.yaml")


_ROLES = config.household().get("roles") or {}
_PRONOUNS = {
    "he": ("he", "his", "him", "himself"),
    "she": ("she", "her", "her", "herself"),
}


def _pronouns(key: str, default: str = "he") -> tuple[str, str, str, str]:
    return _PRONOUNS.get(str(_ROLES.get(key) or default).lower(), _PRONOUNS[default])


OWNER = str(_ACCESS.get("owner") or "") or "the owner"
# How the owner is addressed in English, from people.yaml: "sir".
OWNER_TITLE = str((_PEOPLE.get(OWNER) or {}).get("address_as") or "")
OWNER_NICKNAME = str(_ROLES.get("owner_nickname") or OWNER)
OWNER_HE, OWNER_HIS, OWNER_HIM, OWNER_HIMSELF = _pronouns("owner_pronouns")

# The elderly person Iris looks after. Empty: nobody, and Iris's instructions
# say nothing about caring for anyone.
ELDER = str(_ROLES.get("elder") or "")
ELDER_RELATION = str(_ROLES.get("elder_relation") or "relative")
ELDER_HE, ELDER_HIS, ELDER_HIM, ELDER_HIMSELF = _pronouns("elder_pronouns")
# What only this household knows about looking after them, said after the
# general carer's part of the instructions.
ELDER_NOTES = " ".join(str(_ROLES.get("elder_notes") or "").split())
EMERGENCY = str(config.place().get("emergency_number") or "") or "the emergency number"

# Somebody else in the house, for the examples in Iris's tools.
HELPER = str(_ROLES.get("helper") or "")
HELPER_HE, HELPER_HIS, HELPER_HIM, HELPER_HIMSELF = _pronouns("helper_pronouns", "she")

# The name examples use for "somebody in the house who is not the owner".
SOMEONE = ELDER or HELPER or "Sam"
SOMEONE_HE, SOMEONE_HIS, SOMEONE_HIM, _ = (
    (ELDER_HE, ELDER_HIS, ELDER_HIM, ELDER_HIMSELF) if ELDER
    else (HELPER_HE, HELPER_HIS, HELPER_HIM, HELPER_HIMSELF) if HELPER
    else _PRONOUNS["he"]
)
OTHER = HELPER or "Sam"


def slug(name: str) -> str:
    folded = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return folded or "owner"


# The tool that messages the owner is named after them: message_alex.
MESSAGE_TOOL = f"message_{slug(OWNER)}"


def _room(area: str) -> str:
    return str((_ACCESS.get("room_names") or {}).get(area) or area.replace("_", " "))


# Rooms anyone may control, as said: "the kitchen and the upstairs bedroom".
SHARED_ROOMS = " and ".join(_room(a) for a in (_ACCESS.get("shared_rooms") or ["kitchen"]))
# The owner's own room: where a station takes whoever speaks to be them.
_OWN_AREA = next((str(s.get("area")) for s in _STATIONS.values()
                  if isinstance(s, dict) and s.get("speaker") == OWNER and s.get("area")), "")
OWNER_ROOM = _room(_OWN_AREA) if _OWN_AREA else f"{OWNER}'s room"
# Where the owner-only camera is (household.yaml cameras.private_room).
PRIVATE_ROOM = _room(config.camera("private_room")) if config.camera("private_room") else "the private room"
