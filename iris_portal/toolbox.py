"""Every tool Iris has, where she has it, and how often she reaches for it.

The list is built the way the live agent builds it (`KitchenTools.schemas()`
per station, plus the two bot-level tools), so a tool that only exists where
there is a speaker, or only while voices are told apart, shows up exactly
where it is. Usage comes from the kitchen-voice journal, which logs every
call with its arguments but not its station, and from portal.db.
"""

from __future__ import annotations

import ast
import json
import subprocess
import time
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import bot
import roles
import tools
from house import voice_model
from stations import all_stations

import agent
import data

USAGE_DAYS = 14
RECENT = 5
ARGS_CHARS = 240

# Grouped by what they are for, in the order a person would look for them.
GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Conversation", ("end_conversation", "keep_telling", "recall_earlier", "who_is_speaking")),
    ("Music", ("play_music", "music_control")),
    ("Timers", ("set_timer", "cancel_timer", "check_timers")),
    ("House & devices", ("house_conditions", "list_devices", "control_device")),
    ("Cameras", ("look_at_kitchen", "look_here", "look_upstairs", "introduce_person")),
    ("Lists & calendar", ("add_to_shopping_list", "read_shopping_list", "read_calendar", "add_to_calendar")),
    ("Habits & routines", ("record_habit", "check_habit", "set_routine", "remind_of_event", "list_routines", "drop_routine")),
    ("Memory & rules", ("remember", "recall", "forget_fact", "conversation_report",
                        "set_house_rule", "list_house_rules", "drop_house_rule")),
    ("Messages & errands", (roles.MESSAGE_TOOL, "alert_family", "errand_reply", "leave_errand")),
    ("Voices & wake word", ("learn_voice", "next_voice_sentence", "finish_voice_lesson", "correct_speaker",
                            "record_wake_word", "next_wake_word", "finish_wake_recording",
                            "delete_wake_recordings")),
    ("Knowledge", ("ask_hermes", "google_search")),
]
GROUP_OF = {name: group for group, names in GROUPS for name in names}

# Steer the conversation itself rather than the house or any store.
SESSION = {"end_conversation", "keep_telling", "who_is_speaking", "recall_earlier", "look_here"}

GOOGLE_SEARCH = {
    "name": "google_search",
    "description": (
        "Gemini's own Google Search. The live model looks things up on the web by itself "
        "instead of asking Hermes; it is built into the model, so its calls never show up "
        "in the journal and are not counted here."
    ),
    "params": [],
}


UNIT = Path.home() / ".config/systemd/user/kitchen-voice.service"


def _live_web_search() -> bool:
    """house.web_search() as the voice service sees it; the portal turns it
    off in its own process, so it cannot simply be asked."""
    try:
        off = "KITCHEN_WEB_SEARCH=0" in UNIT.read_text()
    except OSError:
        off = False
    return voice_model() == "gemini" and not off


def _params(properties: dict, required: list) -> list[dict]:
    out = []
    for name, spec in (properties or {}).items():
        kind = spec.get("type", "")
        if spec.get("type") == "array":
            kind = f"list of {spec.get('items', {}).get('type', 'items')}"
        out.append({
            "name": name,
            "type": kind,
            "enum": [str(v) for v in spec.get("enum", [])],
            "required": name in (required or []),
            "description": spec.get("description", ""),
        })
    return out


def _quiet(**_kw) -> None:
    return None


def _station_tools() -> dict[str, list]:
    out = {}
    for sid, station in all_stations().items():
        kt = tools.KitchenTools(notify=_quiet, speak=None, working=lambda _b: None, station=station)
        out[sid] = [*kt.schemas(), bot.END_CONVERSATION, bot.KEEP_TELLING]
    return out


# -- usage ---------------------------------------------------------------------------

_usage_cache: tuple[float, list[dict]] | None = None


def _args(text: str):
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        return text.strip()[:ARGS_CHARS]
    return value


def _clip_args(value) -> str:
    if isinstance(value, dict):
        text = ", ".join(f"{k}={v!r}" for k, v in value.items())
    else:
        text = str(value)
    return text if len(text) <= ARGS_CHARS else text[:ARGS_CHARS] + "…"


def _voice_calls() -> list[dict]:
    """Calls at the stations, each given the station of the wake word before it."""
    global _usage_cache
    if _usage_cache and time.monotonic() - _usage_cache[0] < 120:
        return _usage_cache[1]
    try:
        out = subprocess.run(
            ["journalctl", "--user", "-u", "kitchen-voice", "--since", f"-{USAGE_DAYS}d", "--no-pager",
             "-o", "short-iso", "--grep", r"wake word heard at|Calling function \["],
            capture_output=True, text=True, timeout=45,
        ).stdout
    except Exception:  # noqa: BLE001
        out = ""
    wake = data._JOURNAL_PATTERNS[0][0]
    calls, station = [], None
    for line in out.splitlines():
        if m := wake.search(line):
            station = m[1]
            continue
        head, sep, rest = line.partition("Calling function [")
        if not sep:
            continue
        name, _, tail = rest.partition(":")
        args = tail.partition("] with arguments ")[2]
        calls.append({"name": name, "at": head.split(" ", 1)[0][:19], "where": station or "",
                      "args": _clip_args(_args(args)) if args else ""})
    _usage_cache = (time.monotonic(), calls)
    return calls


def _portal_calls() -> list[dict]:
    since = (datetime.now() - timedelta(days=USAGE_DAYS)).isoformat(timespec="seconds")
    try:
        with closing(agent.connect()) as db:
            rows = db.execute(
                "SELECT text, at, meta FROM messages WHERE role = 'tool' AND at >= ? ORDER BY id", (since,)
            ).fetchall()
    except Exception:  # noqa: BLE001
        return []
    out = []
    for row in rows:
        try:
            meta = json.loads(row["meta"] or "{}")
        except ValueError:
            meta = {}
        out.append({"name": row["text"], "at": row["at"][:19], "where": "portal",
                    "args": _clip_args(meta.get("args") or {}), "refused": bool(meta.get("refused"))})
    return out


# -- the catalogue -----------------------------------------------------------------------


def catalogue(operator: str, room: str) -> dict:
    per_station = _station_tools()
    portal_kt = agent.hands(agent.portal_station(room, operator))
    portal = {t["function"]["name"]: t["function"] for t in agent.tool_specs(portal_kt)}

    entries: dict[str, dict] = {}
    for sid, schemas in per_station.items():
        for s in schemas:
            entry = entries.setdefault(s.name, {
                "name": s.name, "description": s.description,
                "params": _params(s.properties, s.required), "where": [],
            })
            entry["where"].append(sid)
    for name, fn in portal.items():
        entry = entries.setdefault(name, {
            "name": name, "description": fn["description"],
            "params": _params(fn["parameters"]["properties"], fn["parameters"]["required"]), "where": [],
        })
        entry["where"].append("portal")
    if _live_web_search():
        entries["google_search"] = {**GOOGLE_SEARCH, "where": list(per_station), "builtin": True}

    calls = sorted(_voice_calls() + _portal_calls(), key=lambda c: c["at"])
    for entry in entries.values():
        name = entry["name"]
        mine = [c for c in calls if c["name"] == name]
        # Two stations in use at once mislead the wake-word attribution; a
        # tool only one station has can only have been called there.
        voiced = [w for w in entry["where"] if w != "portal"]
        if len(voiced) == 1:
            mine = [{**c, "where": voiced[0]} if c["where"] != "portal" else c for c in mine]
        by: dict[str, int] = {}
        for c in mine:
            by[c["where"] or "?"] = by.get(c["where"] or "?", 0) + 1
        entry.update({
            "group": GROUP_OF.get(name, "Other"),
            "changes": name not in agent.READ_ONLY and name not in SESSION and not entry.get("builtin"),
            "guarded": name in tools.CHANGES,
            "needs_actions": "portal" in entry["where"] and name not in agent.READ_ONLY,
            "uses": {"total": len(mine), "by": by, "last": mine[-1]["at"] if mine else None,
                     "recent": list(reversed(mine[-RECENT:]))},
        })

    order = [name for _, names in GROUPS for name in names]
    listed = sorted(entries.values(), key=lambda e: (order.index(e["name"]) if e["name"] in order else len(order), e["name"]))
    stations = [{"id": sid, "name": st.name} for sid, st in all_stations().items()]
    stations.append({"id": "portal", "name": "this portal"})
    return {
        "tools": listed,
        "groups": [g for g, _ in GROUPS] + ["Other"],
        "stations": stations,
        "days": USAGE_DAYS,
        "unattributed": "the journal does not say which station a call came from; it is the one whose wake word came last",
    }
