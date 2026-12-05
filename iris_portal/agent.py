"""Iris, typed to.

The live agent is a realtime speech-to-speech session; there is no text door
into it, and adding one to the process the kitchen depends on would make the
portal a way to break the kitchen. So the portal runs Iris's text twin here:
the same instructions (`bot.live_prompt`), the same hands (`tools.KitchenTools`,
so the same access rules and the same Home Assistant, memory and errand
stores), behind a text model on the same provider's chat API.

What differs is said in the instructions: the conversation is typed, the
portal is a "station" with no microphone, camera or speaker, and the person
typing is whoever the settings say, with exactly that person's rights.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sqlite3
import time
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path

import httpx

# Before importing the agent's modules: with Gemini's built-in search off,
# the prompt and ask_hermes route current facts to Hermes, which the chat API
# can reach; the built-in search exists only inside the Live session.
os.environ.setdefault("KITCHEN_WEB_SEARCH", "0")

import bot  # noqa: E402
import devices  # noqa: E402
import memory  # noqa: E402
import people  # noqa: E402
import roles  # noqa: E402
from house import secret  # noqa: E402
from stations import KITCHEN, Station, all_stations  # noqa: E402
from tools import KitchenTools  # noqa: E402

DB = Path(__file__).resolve().parent / "portal.db"

ENDPOINTS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GOOGLE_API_KEY"),
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
}

# Tools that only look. Everything else changes something in the house, in a
# store, or in somebody's phone, and is refused while actions are off.
READ_ONLY = {
    "check_timers", "house_conditions", "list_devices", "read_shopping_list",
    "read_calendar", "look_at_kitchen", "check_habit", "list_routines",
    "recall", "conversation_report", "list_house_rules", "ask_hermes",
}
# Meaningless without a microphone or a camera facing the person.
NOT_HERE = {
    "who_is_speaking", "learn_voice", "next_voice_sentence", "finish_voice_lesson",
    "correct_speaker", "look_here", "recall_earlier",
    "record_wake_word", "next_wake_word", "finish_wake_recording",
}

RESULT_CHARS = 4000
HISTORY_TURNS = 16

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id        INTEGER PRIMARY KEY,
    started   TEXT NOT NULL,
    operator  TEXT NOT NULL,
    room      TEXT NOT NULL,
    title     TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS messages (
    id        INTEGER PRIMARY KEY,
    session   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    at        TEXT NOT NULL,
    role      TEXT NOT NULL,
    text      TEXT NOT NULL,
    meta      TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session, id);
"""


def connect() -> sqlite3.Connection:
    fresh = not DB.exists()
    db = sqlite3.connect(DB, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(_SCHEMA)
    if fresh:
        DB.chmod(0o600)
    return db


def _stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def new_session(operator: str, room: str) -> int:
    with closing(connect()) as db, db:
        return db.execute(
            "INSERT INTO sessions (started, operator, room) VALUES (?, ?, ?)",
            (_stamp(), operator, room),
        ).lastrowid


def _record(session: int, role: str, text: str, meta: dict | None = None) -> None:
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO messages (session, at, role, text, meta) VALUES (?, ?, ?, ?, ?)",
            (session, _stamp(), role, text, json.dumps(meta or {}, default=str)),
        )
        if role == "user":
            db.execute(
                "UPDATE sessions SET title = ? WHERE id = ? AND title = ''",
                (text[:80], session),
            )


def _session_exists(session: int) -> bool:
    with closing(connect()) as db:
        return db.execute("SELECT 1 FROM sessions WHERE id = ?", (session,)).fetchone() is not None


def _earlier(session: int) -> list[dict]:
    """The session so far, as chat turns: what was typed and what she said."""
    with closing(connect()) as db:
        rows = db.execute(
            "SELECT role, text FROM messages WHERE session = ? AND role IN ('user', 'iris') "
            "ORDER BY id DESC LIMIT ?",
            (session, HISTORY_TURNS),
        ).fetchall()
    return [
        {"role": "user" if r["role"] == "user" else "assistant", "content": r["text"]}
        for r in reversed(rows)
    ]


def portal_station(room: str, operator: str) -> Station:
    """The portal as a station: in `room`, typed to by `operator`.

    Built from the station already in that room when there is one, so music
    plays on that room's player and "here" means that room; the portal itself
    has no microphone, camera or speaker of its own.
    """
    rules = devices.policy()
    base = next((s for s in all_stations().values() if s.area == room), None)
    if base is None:
        base = dataclasses.replace(KITCHEN, area=room, name=rules.room_name(room), player="")
    return dataclasses.replace(
        base,
        id="portal",
        device=f"the Iris portal, a text terminal on {roles.OWNER}'s computer (typed, not spoken)",
        camera=False,
        front_camera=False,
        errands=False,
        keep_conversations=False,
        speaker=operator,
        adb="",
        url_env="",
        watch=False,
        wake_port=0,
    )


def _text_clause(operator: str, language: str) -> str:
    name = people.spoken_names((operator,))[0]
    lang = {
        "en": "Write in English.",
        "it": "Write in Italian.",
    }.get(language, "Write in the language they type in.")
    return (
        "THIS CONVERSATION IS TYPED, NOT SPOKEN. Everything above about being heard out "
        "loud, wake words, the microphone, sign-offs and end_conversation does not apply "
        f"here. {name} is typing to you in the Iris portal, a text terminal, and reads "
        "your replies on a screen. Keep the butler's character, and keep replies short "
        "and direct. Plain text, with a short list or **bold** only where it truly helps. "
        f"{lang} Use your tools exactly as you would at a station; when one is refused "
        "because actions are switched off in the portal, say so plainly in one sentence "
        "and do not retry it."
    )


class Bus:
    """Things Iris says unasked (a timer ringing), for every open portal page."""

    def __init__(self) -> None:
        self._queues: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._queues.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._queues.discard(queue)

    def publish(self, event: dict) -> None:
        for queue in list(self._queues):
            if not queue.full():
                queue.put_nowait(event)


bus = Bus()
_hands: dict[tuple[str, str], KitchenTools] = {}


def hands(station: Station) -> KitchenTools:
    """One set of hands per room and person, so a timer set here keeps running."""
    key = (station.area, station.speaker)
    found = _hands.get(key)
    if found is None:

        async def speak(text: str) -> None:
            bus.publish({"t": "unprompted", "text": text, "at": _stamp()})

        def notify(**kw) -> None:
            if kw:
                bus.publish({"t": "display", **kw})

        found = _hands[key] = KitchenTools(
            notify=notify, speak=speak, working=lambda _busy: None, station=station
        )
    else:
        found._station = station
    return found


def tool_specs(kt: KitchenTools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": s.name,
                "description": s.description,
                "parameters": {"type": "object", "properties": s.properties, "required": s.required},
            },
        }
        for s in kt.schemas()
        if s.name not in NOT_HERE
    ]


async def instructions(station: Station, operator: str, language: str, kt: KitchenTools) -> str:
    parts = [await asyncio.to_thread(bot.live_prompt, station), _text_clause(operator, language)]
    if about := people.briefing((operator,)):
        parts.append(about)
    try:
        if facts := memory.briefing((operator,), operator):
            parts.append(facts)
    except Exception:  # noqa: BLE001
        pass
    try:
        if house := await asyncio.wait_for(devices.summary(kt.registry), 6):
            parts.append(f"[the house now] {house}")
    except Exception:  # noqa: BLE001
        pass
    parts.append(f"[the house clock] It is {bot.local_time()}.")
    return "\n\n".join(parts)


def _clip(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= RESULT_CHARS else text[:RESULT_CHARS] + "…"


async def _call(kt: KitchenTools, name: str, args: dict, actions: bool) -> tuple[dict, bool]:
    """Run one tool. Returns (result, refused)."""
    if name not in READ_ONLY and not actions:
        return {
            "refused": True,
            "reason": "Actions are switched off in the Iris portal settings, so nothing was changed.",
        }, True
    method: Callable | None = kt.method(name)
    if method is None or name in NOT_HERE:
        return {"error": f"There is no tool called {name} here."}, True
    try:
        return await method(**args), False
    except TypeError as err:
        return {"error": f"Bad arguments for {name}: {err}"}, False
    except Exception as err:  # noqa: BLE001
        return {"error": f"That did not work: {err}"}, False


async def run(session: int | None, text: str, settings: dict) -> AsyncIterator[dict]:
    """One typed turn, as a stream of events for the terminal to draw."""
    operator, room = settings["operator"], settings["room"]
    if session is None or not _session_exists(session):
        session = new_session(operator, room)
    yield {"t": "session", "id": session}

    provider = settings["provider"]
    model = settings["gemini_model"] if provider == "gemini" else settings["openai_model"]
    url, key_name = ENDPOINTS[provider]
    try:
        key = secret(key_name)
    except SystemExit:
        yield {"t": "error", "text": f"{key_name} is not in ~/.ka_secrets."}
        return

    station = portal_station(room, operator)
    kt = hands(station)
    earlier = _earlier(session)
    _record(session, "user", text, {"operator": operator, "room": room})

    started = time.monotonic()
    yield {"t": "status", "text": "briefing"}
    try:
        system = await instructions(station, operator, settings["language"], kt)
        specs = tool_specs(kt)
    except Exception as err:  # noqa: BLE001
        yield {"t": "error", "text": f"Could not prepare Iris: {err}"}
        return
    messages: list[dict] = [{"role": "system", "content": system}, *earlier, {"role": "user", "content": text}]
    yield {"t": "status", "text": f"thinking · {model}"}

    reply = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10)) as client:
        for round_ in range(settings["max_rounds"] + 1):
            body = {"model": model, "messages": messages}
            if round_ < settings["max_rounds"]:
                body["tools"] = specs
            try:
                response = await client.post(url, json=body, headers={"Authorization": f"Bearer {key}"})
            except httpx.HTTPError as err:
                yield {"t": "error", "text": f"{provider} did not answer: {err}"}
                return
            if response.status_code != 200:
                detail = response.text[:400]
                try:
                    err = response.json()
                    err = err[0] if isinstance(err, list) else err
                    detail = err.get("error", {}).get("message", detail)
                except Exception:  # noqa: BLE001
                    pass
                yield {"t": "error", "text": f"{provider} {response.status_code}: {detail}"}
                _record(session, "error", detail)
                return
            data = response.json()
            message = data["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            if not calls:
                reply = (message.get("content") or "").strip()
                break
            # Echoed back whole: Gemini's thought signatures ride on the calls.
            messages.append({k: v for k, v in message.items() if v is not None})
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                yield {"t": "tool", "name": name, "args": args}
                t0 = time.monotonic()
                result, refused = await _call(kt, name, args, settings["actions"])
                ms = round((time.monotonic() - t0) * 1000)
                clipped = _clip(result)
                yield {"t": "result", "name": name, "result": clipped, "refused": refused, "ms": ms}
                _record(session, "tool", name, {"args": args, "result": clipped, "refused": refused, "ms": ms})
                messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": clipped})
            yield {"t": "status", "text": f"thinking · {model}"}

    ms = round((time.monotonic() - started) * 1000)
    if not reply:
        reply = "…"
    _record(session, "iris", reply, {"model": model, "ms": ms})
    yield {"t": "reply", "text": reply, "ms": ms, "model": model}
