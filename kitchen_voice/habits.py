#!/usr/bin/env python3
"""What the household did, and when it last did it.

The point of this is a question nobody can answer from memory at nine in the
morning: has he taken his pill yet? Nothing else in the house keeps that, so
it is kept here — a small SQLite file on the HomeLab, never leaving it.

Three deliberate choices.

**Local, and in one file.** This is medication history about someone who did
not ask to have it stored, so it lives in `habits.db` next to the code rather
than in Home Assistant's recorder, in Frigate, or in any cloud. The household
chose to let the model read it when asked; it does not follow that the model
should be handed it unasked, so nothing here is volunteered — every read goes
through a tool call the model had to decide to make.

**Keyed on Frigate's label, not on what the model typed.** "Nonno", "nonno" and
"Grandpa" are one man, and three keys would be three medication histories, each
one wrong and none of them obviously so.

**Nudges are recorded as carefully as doses.** Reminding someone twice is
worse than not reminding them, so a nudge is written down before it is spoken
and a restart cannot undo that.
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path

from loguru import logger

import config
import people
from people import Routine
import roles

DB = Path(os.environ.get("KITCHEN_HABITS", config.data("habits.db")))

# How often to look for a routine that is due and undone.
WATCH_SECONDS = float(os.environ.get("KITCHEN_HABITS_WATCH", "30"))

# How long the microphone stays open after a nudge. A reminder is a question,
# so an answer has to be able to land — "yes, I took it" is the whole point.
# Short on purpose: the first unprompted announcement in this project left the
# gate open for 25 s, and the agent spent them transcribing the television.
NUDGE_LISTEN = float(os.environ.get("KITCHEN_HABITS_LISTEN", "12"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY,
    person  TEXT NOT NULL,
    what    TEXT NOT NULL,
    at      TEXT NOT NULL,
    note    TEXT
);
CREATE INDEX IF NOT EXISTS events_lookup ON events(person, at);

CREATE TABLE IF NOT EXISTS nudges (
    id      INTEGER PRIMARY KEY,
    person  TEXT NOT NULL,
    what    TEXT NOT NULL,
    at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS nudges_lookup ON nudges(person, at);

CREATE TABLE IF NOT EXISTS routines (
    id      INTEGER PRIMARY KEY,
    person  TEXT NOT NULL,
    what    TEXT NOT NULL,
    start   TEXT NOT NULL,
    finish  TEXT NOT NULL,
    remind  TEXT,
    set_by  TEXT NOT NULL,
    at      TEXT NOT NULL,
    off     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS dated (
    id      INTEGER PRIMARY KEY,
    person  TEXT NOT NULL,
    what    TEXT NOT NULL,
    remind  TEXT NOT NULL,
    event   TEXT NOT NULL,
    how     TEXT NOT NULL,
    days    TEXT NOT NULL DEFAULT '',
    set_by  TEXT NOT NULL,
    at      TEXT NOT NULL
);
"""

# Routines set by voice, per person. A cap because every one of them can make
# the assistant speak unasked, and a list nobody can recite is a list nobody
# can check.
MAX_ROUTINES = int(os.environ.get("KITCHEN_MAX_ROUTINES", "8"))
MAX_REMIND_CHARS = 200
MAX_DATED = int(os.environ.get("KITCHEN_MAX_DATED", "8"))
# A dated reminder not given in a good morning is given the first time they
# are seen in the kitchen that day, but not at an hour when it would wake or
# worry anyone.
DATED_HOURS = (time(7, 0), time(21, 30))


def _connect() -> sqlite3.Connection:
    fresh = not DB.exists()
    db = sqlite3.connect(DB, timeout=5)
    db.row_factory = sqlite3.Row
    db.executescript(_SCHEMA)
    if "off" not in {row[1] for row in db.execute("PRAGMA table_info(routines)")}:
        try:
            db.execute("ALTER TABLE routines ADD COLUMN off INTEGER NOT NULL DEFAULT 0")
            db.commit()
        except sqlite3.OperationalError:  # the portal and the agent both open this file
            pass
    if fresh:
        # Owner-only. SQLite would otherwise create it 0644, and this is one
        # man's medication history sitting in a directory other services read.
        DB.chmod(0o600)
    return db


def _blocking_record(person: str, what: str, note: str | None, at: datetime) -> dict:
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO events (person, what, at, note) VALUES (?, ?, ?, ?)",
            (person, what, at.isoformat(timespec="seconds"), note),
        )
    return {"ok": True, "recorded": what, "for": person, "at": at.strftime("%H:%M on %d %b")}


def _blocking_history(person: str | None, what: str | None, since: date | None, limit: int) -> list:
    # Substring matching on `what`, because this is filled in by voice: "tablet"
    # has to find "morning tablet" or the history is unsearchable by the
    # words anyone would actually use.
    clauses, args = [], []
    if person:
        clauses.append("person = ?")
        args.append(person)
    if what:
        clauses.append("lower(what) LIKE ?")
        args.append(f"%{what.lower()}%")
    if since:
        clauses.append("at >= ?")
        args.append(since.isoformat())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    args.append(limit)
    with closing(_connect()) as db:
        rows = db.execute(
            f"SELECT person, what, at, note FROM events {where} ORDER BY at DESC LIMIT ?", args
        ).fetchall()
    return [dict(row) for row in rows]


async def record(who: str, what: str, note: str | None = None) -> dict:
    """Write down that somebody did something, just now."""
    person = people.label_for(who)
    what = what.strip()
    if not what:
        return {"error": "What was it they did?"}
    result = await asyncio.to_thread(_blocking_record, person, what, note, datetime.now())
    logger.info(f"habit recorded: {person} / {what}")
    return result


async def history(
    who: str | None = None, what: str | None = None, days: int = 30, limit: int = 40
) -> list[dict]:
    """Everything matching, most recent first."""
    person = people.label_for(who) if who else None
    since = date.today() - timedelta(days=max(0, days)) if days else None
    return await asyncio.to_thread(_blocking_history, person, what, since, limit)


async def last(who: str, what: str) -> datetime | None:
    """When they last did it, or None if it was never written down."""
    rows = await history(who, what, days=0, limit=1)
    if not rows:
        return None
    try:
        return datetime.fromisoformat(rows[0]["at"])
    except ValueError:
        return None


async def done_today(who: str, what: str) -> bool:
    when = await last(who, what)
    return when is not None and when.date() == date.today()


def _blocking_claim_nudge(person: str, what: str, today: str) -> bool:
    """Record a nudge, and say whether this is the first one today.

    One statement, so the check and the write cannot be separated. Asking
    "have we nudged?" and then writing "we have now" as two steps is a race
    that ends with an elderly man being asked about his pill twice.
    """
    with closing(_connect()) as db, db:
        already = db.execute(
            "SELECT 1 FROM nudges WHERE person = ? AND what = ? AND at >= ? LIMIT 1",
            (person, what, today),
        ).fetchone()
        if already:
            return False
        db.execute(
            "INSERT INTO nudges (person, what, at) VALUES (?, ?, ?)",
            (person, what, datetime.now().isoformat(timespec="seconds")),
        )
        return True


async def claim_nudge(person: str, what: str) -> bool:
    return await asyncio.to_thread(
        _blocking_claim_nudge, person, what, date.today().isoformat()
    )


def _blocking_nudged(person: str, what: str, today: str) -> bool:
    with closing(_connect()) as db:
        return db.execute(
            "SELECT 1 FROM nudges WHERE person = ? AND what = ? AND at >= ? LIMIT 1",
            (person, what, today),
        ).fetchone() is not None


def _blocking_release_morning(person: str, today: str) -> int:
    with closing(_connect()) as db, db:
        row = db.execute(
            "SELECT at FROM nudges WHERE person = ? AND what = ? AND at >= ? ORDER BY at LIMIT 1",
            (person, MORNING, today),
        ).fetchone()
        if not row:
            return 0
        # The routines folded into the greeting were claimed in the same breath.
        until = (datetime.fromisoformat(row[0]) + timedelta(seconds=5)).isoformat(timespec="seconds")
        return db.execute(
            "DELETE FROM nudges WHERE person = ? AND at >= ? AND at <= ?", (person, row[0], until)
        ).rowcount


async def release_morning(person: str) -> int:
    """Hand back today's good morning, and the reminders that went with it,
    when it was never said: claimed when Nonno said "alexa" at 07:39 on
    10-24, then nothing was spoken, and every later chance was skipped as
    already done."""
    return await asyncio.to_thread(_blocking_release_morning, person, date.today().isoformat())


async def nudged_today(person: str, what: str) -> bool:
    return await asyncio.to_thread(_blocking_nudged, person, what, date.today().isoformat())


def _blocking_first_nudge(person: str, what: str, today: str) -> str | None:
    with closing(_connect()) as db:
        row = db.execute(
            "SELECT at FROM nudges WHERE person = ? AND what = ? AND at >= ? ORDER BY at LIMIT 1",
            (person, what, today),
        ).fetchone()
    return row[0] if row else None


# -- routines set by voice ----------------------------------------------------
#
# Kept here rather than in `people.yaml`, which is hand-edited and commented
# and would not survive being rewritten by a program. Both kinds are swept the
# same way; a spoken one with the same name as a written one replaces it until
# it is dropped again.

_CLOCK = re.compile(r"(\d{1,2})(?:[:.h](\d{2}))?\s*(am|pm)?", re.IGNORECASE)


def window(text: str) -> tuple[time, time]:
    """"07:00-11:00", "7-11", "7.30 to 11", "8pm-10pm" — two times, in order.

    Raises ValueError for anything else. A window guessed wrong is a pill
    reminder at the wrong end of the day, so nothing is guessed.
    """
    found = _CLOCK.findall(text or "")
    if len(found) != 2:
        raise ValueError(text)
    times = []
    for hour, minute, half in found:
        hour, minute = int(hour), int(minute or 0)
        if half:
            if not 1 <= hour <= 12:
                raise ValueError(text)
            hour = hour % 12 + (12 if half.lower() == "pm" else 0)
        if hour > 23 or minute > 59:
            raise ValueError(text)
        times.append(time(hour, minute))
    if times[0] == times[1]:
        raise ValueError(text)
    return times[0], times[1]


def _blocking_set_routine(person: str, what: str, start: time, finish: time, remind: str | None, set_by: str) -> dict:
    with closing(_connect()) as db, db:
        same = db.execute(
            "SELECT id FROM routines WHERE person = ? AND lower(what) = lower(?)", (person, what)
        ).fetchone()
        if not same:
            count = db.execute("SELECT count(*) FROM routines WHERE person = ?", (person,)).fetchone()[0]
            if count >= MAX_ROUTINES:
                return {"error": f"There are already {count} routines for them; drop one first."}
        values = (
            start.strftime("%H:%M"), finish.strftime("%H:%M"), remind, set_by,
            datetime.now().isoformat(timespec="seconds"),
        )
        if same:
            # Saying it again is asking for it, so a paused one comes back on.
            db.execute(
                "UPDATE routines SET start = ?, finish = ?, remind = ?, set_by = ?, at = ?, off = 0 WHERE id = ?",
                (*values, same["id"]),
            )
        else:
            db.execute(
                "INSERT INTO routines (start, finish, remind, set_by, at, person, what) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (*values, person, what),
            )
    return {"ok": True, "updated": bool(same)}


def set_routine(who: str, what: str, between: str, remind: str | None, set_by: str) -> dict:
    person = people.label_for(who)
    what = " ".join((what or "").split())
    if not person or not what:
        return {"error": "Whose routine is it, and what is the thing they do?"}
    try:
        start, finish = window(between)
    except ValueError:
        return {"error": f"I could not read '{between}' as a time window; ask for it as two times, like 07:00-11:00."}
    remind = " ".join((remind or "").split())[:MAX_REMIND_CHARS] or None
    result = _blocking_set_routine(person, what, start, finish, remind, set_by)
    if result.get("ok"):
        logger.info(f"routine {'updated' if result['updated'] else 'set'} by {set_by}: {person} / {what} {start:%H:%M}-{finish:%H:%M}")
        result.update(
            {"for": person, "what": what, "between": f"{start:%H:%M}-{finish:%H:%M}", "reminds": bool(remind)}
        )
    return result


def _spoken_routines(person: str | None = None) -> list[dict]:
    with closing(_connect()) as db:
        if person:
            rows = db.execute("SELECT * FROM routines WHERE person = ? ORDER BY id", (person,)).fetchall()
        else:
            rows = db.execute("SELECT * FROM routines ORDER BY person, id").fetchall()
    return [dict(row) for row in rows]


def routines_for(label: str, paused: bool = False) -> list[Routine]:
    """Everything this person is expected to do, written down or spoken.

    Paused ones are left out unless asked for, so nothing that reminds,
    greets or briefs can act on one by forgetting to check.
    """
    profile = people.load().get(label)
    spoken = {}
    for row in _spoken_routines(label):
        try:
            start, finish = window(f"{row['start']}-{row['finish']}")
        except ValueError:
            continue
        spoken[row["what"].lower()] = Routine(
            row["what"], start, finish, row["remind"], spoken=True, off=bool(row["off"])
        )
    written = [r for r in (profile.routines if profile else ()) if r.what.lower() not in spoken]
    return [r for r in written + list(spoken.values()) if paused or not r.off]


def pause_routine(who: str, what: str, off: bool) -> dict:
    """Switch a spoken routine off or back on, keeping everything else."""
    person = people.label_for(who)
    if not person:
        return {"error": "Whose routine?"}
    with closing(_connect()) as db, db:
        changed = db.execute(
            "UPDATE routines SET off = ? WHERE person = ? AND lower(what) = lower(?)",
            (int(off), person, " ".join((what or "").split())),
        ).rowcount
    if not changed:
        return {"error": "There is no routine like that set by voice for them."}
    logger.info(f"routine {'paused' if off else 'resumed'}: {person} / {what}")
    return {"ok": True, "for": person, "what": what, "off": off}


def labels_with_routines() -> set[str]:
    with closing(_connect()) as db:
        return {row[0] for row in db.execute("SELECT DISTINCT person FROM routines")}


def list_routines(who: str = "") -> list[dict]:
    """Every routine, or one person's, for reading back."""
    person = people.label_for(who) if who else None
    labels = [person] if person else sorted(set(people.load()) | labels_with_routines())
    out = []
    for label in labels:
        for routine in routines_for(label, paused=True):
            out.append(
                {
                    "who": label,
                    "what": routine.what,
                    "between": f"{routine.start:%H:%M}-{routine.end:%H:%M}",
                    "reminder": routine.remind or "none, only tracked",
                    "set": "by voice" if routine.spoken else "in people.yaml",
                    **({"paused": "switched off; no reminders until it is switched back on"} if routine.off else {}),
                }
            )
    return out


def drop_routine(who: str, what: str) -> dict:
    """Remove a spoken routine by its name, or a fragment of it."""
    person = people.label_for(who)
    fragment = " ".join((what or "").lower().split())
    if not person or not fragment:
        return {"error": "Whose routine, and which one?"}
    rows = [row for row in _spoken_routines(person) if fragment in row["what"].lower()]
    if len(rows) > 1:
        exact = [row for row in rows if row["what"].lower() == fragment]
        if len(exact) != 1:
            return {"ambiguous": [row["what"] for row in rows], "note": "Ask which one."}
        rows = exact
    if not rows:
        profile = people.load().get(person)
        if profile and any(fragment in r.what.lower() for r in profile.routines):
            return {
                "error": "That one is written in the household file, not set by voice, "
                f"so {roles.OWNER} has to remove it there."
            }
        return {"error": "There is no routine like that for them."}
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM routines WHERE id = ?", (rows[0]["id"],))
    logger.info(f"routine dropped: {person} / {rows[0]['what']}")
    return {"ok": True, "dropped": rows[0]["what"], "for": person}


def routines_note(label: str) -> str:
    """One person's routines, short enough for the wake briefing."""
    parts = [
        f"{r.what} {r.start:%H:%M}-{r.end:%H:%M}" + ("" if r.remind else " (tracked, no reminder)")
        for r in routines_for(label)
    ]
    return "routines (remind only within these hours): " + ", ".join(parts) if parts else ""


# -- reminders of a coming event ----------------------------------------------
#
# "AMSA picks up the mattresses on Tuesday, remind Nonno": a routine is every
# day for good and a fact has no date, so on 2026-11-08 this was filed as a
# fact about Alex, reached Nonno once by luck in a good morning, and
# would have gone on being briefed after Tuesday. These carry the date of the
# event, are said on the days asked for, and are deleted once it has passed.

HOW = ("every_morning", "day_before_and_day", "on_days")

_WEEKDAYS = {
    **{d: i for i, d in enumerate(("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))},
    **{d: i for i, d in enumerate(("lunedi", "martedi", "mercoledi", "giovedi", "venerdi", "sabato", "domenica"))},
}


def day_of(text: str, today: date | None = None) -> date:
    """'2026-11-17', 'today', 'tomorrow', 'domani', 'dopodomani', or a weekday
    (the next one after today). Raises ValueError for anything else: a
    reminder on the wrong day is worse than being asked again."""
    today = today or date.today()
    word = " ".join((text or "").lower().replace("ì", "i").replace("’", "'").split())
    if word in ("today", "oggi"):
        return today
    if word in ("tomorrow", "domani"):
        return today + timedelta(days=1)
    if word in ("day after tomorrow", "the day after tomorrow", "dopodomani"):
        return today + timedelta(days=2)
    if word in _WEEKDAYS:
        return today + timedelta(days=(_WEEKDAYS[word] - today.weekday() - 1) % 7 + 1)
    return date.fromisoformat(word)


def spoken_day(day: date, today: date | None = None) -> str:
    today = today or date.today()
    if day == today:
        return f"today, {day:%A} {day.day} {day:%B}"
    if day == today + timedelta(days=1):
        return f"tomorrow, {day:%A} {day.day} {day:%B}"
    return f"on {day:%A} {day.day} {day:%B}"


def _blocking_purge_dated(today: str) -> int:
    with closing(_connect()) as db, db:
        return db.execute("DELETE FROM dated WHERE event < ?", (today,)).rowcount


def _dated_rows(person: str | None = None) -> list[dict]:
    today = date.today().isoformat()
    if gone := _blocking_purge_dated(today):
        logger.info(f"dated reminders: {gone} past their day, deleted")
    with closing(_connect()) as db:
        if person:
            rows = db.execute("SELECT * FROM dated WHERE person = ? ORDER BY event, id", (person,)).fetchall()
        else:
            rows = db.execute("SELECT * FROM dated ORDER BY person, event, id").fetchall()
    return [dict(row) for row in rows]


def set_dated(who: str, what: str, remind: str, on: str, how: str, days: list[str] | None,
              set_by: str, today: date | None = None) -> dict:
    today = today or date.today()
    person = people.label_for(who)
    what = " ".join((what or "").split())
    remind = " ".join((remind or "").split())[:MAX_REMIND_CHARS]
    if not person or not what or not remind:
        return {"error": "Who is to be reminded, of what event, and what should they be told?"}
    try:
        event = day_of(on, today)
    except ValueError:
        return {"error": f"I could not tell which day '{on}' is; ask for the date."}
    if event < today:
        return {"error": f"{event:%A} {event.day} {event:%B} has already passed; ask for the date."}
    if how not in HOW:
        return {"error": "Ask how often to remind them: every morning until then, the day before and "
                         "on the day, or on particular days."}
    picked: list[date] = []
    if how == "on_days":
        try:
            picked = sorted({day_of(d, today) for d in days or ()})
        except ValueError:
            return {"error": "I could not read one of the days; ask for them as dates."}
        if not picked or picked[0] < today or picked[-1] > event:
            return {"error": "The days to remind on have to be between today and the day itself."}
    with closing(_connect()) as db, db:
        same = db.execute(
            "SELECT id FROM dated WHERE person = ? AND lower(what) = lower(?)", (person, what)
        ).fetchone()
        if not same:
            count = db.execute("SELECT count(*) FROM dated WHERE person = ? AND event >= ?",
                               (person, today.isoformat())).fetchone()[0]
            if count >= MAX_DATED:
                return {"error": f"There are already {count} coming reminders for them; drop one first."}
        values = (remind, event.isoformat(), how, ",".join(d.isoformat() for d in picked), set_by,
                  datetime.now().isoformat(timespec="seconds"))
        if same:
            db.execute("UPDATE dated SET remind = ?, event = ?, how = ?, days = ?, set_by = ?, at = ? "
                       "WHERE id = ?", (*values, same["id"]))
        else:
            db.execute("INSERT INTO dated (remind, event, how, days, set_by, at, person, what) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (*values, person, what))
    logger.info(f"dated reminder {'updated' if same else 'set'} by {set_by}: {person} / {what} "
                f"on {event} ({how}{' ' + values[3] if picked else ''})")
    return {"ok": True, "updated": bool(same), "for": person, "what": what,
            "event": spoken_day(event, today), "when": _schedule(event, how, picked, today)}


def _schedule(event: date, how: str, picked: list[date], today: date) -> str:
    if how == "every_morning":
        return f"every day from today until {event:%A} {event.day} {event:%B}, that day included"
    if how == "day_before_and_day":
        return "the day before and on the day"
    return "on " + ", ".join(f"{d:%A} {d.day} {d:%B}" for d in picked)


def _due(row: dict, today: date) -> bool:
    event = date.fromisoformat(row["event"])
    if today > event:
        return False
    if row["how"] == "every_morning":
        return True
    if row["how"] == "day_before_and_day":
        return today >= event - timedelta(days=1)
    return today.isoformat() in row["days"].split(",")


def dated_key(row: dict) -> str:
    """What a dated reminder is claimed as in `nudges`, once a day."""
    return f"coming: {row['what']}"


def dated_due(label: str, today: date | None = None) -> list[dict]:
    """This person's coming-event reminders to be given today."""
    today = today or date.today()
    return [row for row in _dated_rows(label) if _due(row, today)]


def dated_line(row: dict, today: date | None = None) -> str:
    return f"{row['remind']} ({row['what']}: {spoken_day(date.fromisoformat(row['event']), today)})"


def list_dated(who: str = "") -> list[dict]:
    person = people.label_for(who) if who else None
    today = date.today()
    return [
        {"who": row["person"], "what": row["what"], "reminder": row["remind"],
         "event": spoken_day(date.fromisoformat(row["event"]), today),
         "reminded": _schedule(date.fromisoformat(row["event"]), row["how"],
                               [date.fromisoformat(d) for d in row["days"].split(",") if d], today)}
        for row in _dated_rows(person)
    ]


def drop_dated(who: str, what: str) -> dict | None:
    """Remove a coming-event reminder by name or a fragment; None if none matches."""
    person = people.label_for(who)
    fragment = " ".join((what or "").lower().split())
    rows = [row for row in _dated_rows(person) if fragment and fragment in row["what"].lower()]
    if not rows:
        return None
    if len(rows) > 1:
        exact = [row for row in rows if row["what"].lower() == fragment]
        if len(exact) != 1:
            return {"ambiguous": [row["what"] for row in rows], "note": "Ask which one."}
        rows = exact
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM dated WHERE id = ?", (rows[0]["id"],))
    logger.info(f"dated reminder dropped: {person} / {rows[0]['what']}")
    return {"ok": True, "dropped": rows[0]["what"], "for": person}


def dated_note(label: str) -> str:
    """Coming events this person is being reminded of, for the wake briefing."""
    today = date.today()
    rows = _dated_rows(label)
    if not rows:
        return ""
    return "coming events being reminded of: " + ", ".join(
        f"{row['what']} {spoken_day(date.fromisoformat(row['event']), today)}" for row in rows
    )


MORNING = "morning greeting"


async def morning_greeting(label: str, woke: bool = False) -> tuple[str, str] | None:
    """The first sight of someone in their morning window: what to say, and
    what to keep in mind once it has been said.

    Claimed once a day like a nudge, together with every routine it folds
    in, so that none of them is also nudged on its own afterwards. `woke` is
    for when they woke the assistant themselves, so it answers them first
    and greets within the answer instead of opening with a speech.

    Two parts because an unprompted reply's instructions replace the
    session's for that reply and are gone once it is spoken: the first has
    to carry how to talk to them, and the second is left in the conversation
    so that "sì, l'ho preso" a moment later is still understood.
    """
    person = people.load().get(label)
    if not person or not person.morning_now():
        return None
    if await done_today(label, MORNING) or not await claim_nudge(label, MORNING):
        return None
    due = []
    for routine in await asyncio.to_thread(routines_for, label):
        if routine.remind and routine.now_due() and not await done_today(label, routine.what):
            if await claim_nudge(label, routine.what):
                due.append(routine)
    coming = [row for row in await asyncio.to_thread(dated_due, label)
              if await claim_nudge(label, dated_key(row))]

    import memory  # memory imports this module

    name = person.call_them
    tongue = f"in {person.language}" if person.language else "in their language"
    address = f", addressing them as {person.address_as}" if person.address_as else ""
    known = await asyncio.to_thread(memory.briefing, (label,), label)
    # Asked for as what the reply must contain. Worded as "wish them good
    # morning, then remind them of these sentences", the live model said a
    # charming good morning and nothing else, every time and however firmly
    # the reminders were insisted on.
    must = [f"a good morning to {person.address_as or name}, with warmth and character"]
    must += [r.remind.rstrip(".") for r in due]
    must += [f"this reminder, in your own words and with its day: {dated_line(row)}" for row in coming]
    if person.news:
        must.append("a question whether they would like to hear this morning's news (only ask; give none yet)")
    parts = [
        f"It is {datetime.now():%A %d %B, %H:%M}, and this is the first time today you have "
        f"seen {name} in the kitchen.",
        ("If they asked something, answer it. " if woke else "")
        + f"Reply {tongue}, in two or three sentences of your own, not a list. "
        + f"Your reply must contain all of: {'; '.join(must)}. "
        # 2026-11-08: "Buongiorno Bruno, come sta stamattina?" and ten
        # more seconds of reminders; he answered at once, into a microphone
        # that is off while she speaks, and she closed on the silence after.
        + "Nobody can be heard while you are speaking, so ask at most one question and make "
        "it your very last sentence, with nothing after it: no 'how are you?' at the start.",
    ]
    follow_up = f"[morning] This morning's good morning to {name}."
    if due:
        follow_up += (
            f" It reminds them of {', '.join(r.what for r in due)}. When they answer that they "
            f"have done one, call record_habit for {name} with "
            + " or ".join(f"'{r.what}'" for r in due)
            + ". If they have not, leave it and do not press them."
        )
    if person.news:
        follow_up += (
            f" It offers them the news. If they say yes, call keep_telling and look up today's "
            f"news on what interests them: {'; '.join(person.news)}. Tell the most important "
            "stories of today one or two at a time, a few sentences each, in your own words "
            "and as a conversation rather than a bulletin. Do not ask whether to go on: the "
            "house carries you on to the next story unless they speak. If they say no, drop it."
        )
    parts.append(
        "If you have been told of a plan of theirs for today, it may go in too; never invent one."
    )
    if person.care:
        parts.append("How to be with them: " + " ".join(person.care))
    if known:
        parts.append(known)
    folded = [r.what for r in due] + [row["what"] for row in coming]
    logger.info(f"morning greeting for {name}" + (f" with {', '.join(folded)}" if folded else ""))
    return " ".join(parts), follow_up


async def greeted_note(label: str) -> str | None:
    """For every conversation after today's good morning: not again.

    Each conversation is told to greet them by name, and the model, not
    knowing it already has, opened every one before noon with a fresh
    "buongiorno".
    """
    at = await asyncio.to_thread(_blocking_first_nudge, label, MORNING, date.today().isoformat())
    person = people.load().get(label)
    if not at or not person:
        return None
    name = person.call_them
    return (
        f"[morning] You already wished {name} good morning today, at {at[11:16]}. Do not say "
        f"good morning or 'buongiorno' to {name} again today, and do not repeat the morning "
        f"reminders: greet {name} with a plain 'ciao' or go straight to what they want. If "
        f"{name} says 'buongiorno' first, answering in kind is fine."
    )


class Reminders:
    """Speaks up when a routine is due and there is no record of it.

    Deliberately narrow about when it will talk. It needs all of: the person
    recognised in the kitchen right now, the clock inside their routine's
    window, no record of the thing being done today, no nudge already sent
    today, and nobody mid-conversation. Any one of those missing and it waits.

    That is not caution for its own sake. An assistant that nags is one that
    gets unplugged, and this one is aimed at somebody who did not ask for it.
    """

    def __init__(self, presence, speak, busy) -> None:
        self._presence = presence
        self._speak = speak
        self._busy = busy
        self._watcher: asyncio.Task | None = None
        # Who was recognised at the previous sweep. A morning greeting waits
        # for a second sighting in a row: Frigate confuses Nonno and Rosa,
        # and "buongiorno, Signor Bruno" to Rosa is the error remembered.
        self._seen_before: set[str] = set()

    def start(self) -> None:
        if not self._watcher:
            self._watcher = asyncio.create_task(self._watch())

    async def stop(self) -> None:
        if self._watcher:
            self._watcher.cancel()
            self._watcher = None

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(WATCH_SECONDS)
            try:
                if self._busy():
                    continue  # never interrupt a conversation to start a different one
                await self._sweep()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.warning(f"reminder sweep failed: {err}")

    async def _sweep(self) -> None:
        profiles = people.load()
        here = set(self._presence.labels)
        steady, self._seen_before = here & self._seen_before, here
        for label in sorted(steady):
            if greeting := await morning_greeting(label):
                say, follow_up = greeting
                await self._speak(say, listen=NUDGE_LISTEN, remember=follow_up)
                return
        for label in self._presence.labels:
            person = profiles.get(label)
            name = person.call_them if person else label
            # Their routines go into the good morning, which is still to come.
            if person and person.morning_now() and not await nudged_today(label, MORNING):
                continue
            for routine in await asyncio.to_thread(routines_for, label):
                if not routine.remind or not routine.now_due():
                    continue
                if await done_today(label, routine.what):
                    continue
                if not await claim_nudge(label, routine.what):
                    continue
                logger.info(f"reminding {name} about {routine.what}")
                if routine.spoken:
                    tongue = f" in {person.language}" if person and person.language else ""
                    say = (
                        f"Say this to them{tongue}, keeping its meaning, as one short "
                        f"sentence and nothing else: \"{routine.remind}\""
                    )
                else:
                    say = f"Say exactly this, and nothing else: \"{routine.remind}\""
                await self._speak(
                    f"{name} is in the kitchen and there is no record of "
                    f"'{routine.what}' today. {say} Then listen. If they say they have done it, "
                    f"call record_habit for {name} and '{routine.what}'. "
                    "If they say they have not, leave it and do not press them.",
                    listen=NUDGE_LISTEN,
                )
                return  # one nudge at a time; the rest can wait for the next sweep
            if not DATED_HOURS[0] <= datetime.now().time() <= DATED_HOURS[1]:
                continue
            for row in await asyncio.to_thread(dated_due, label):
                if not await claim_nudge(label, dated_key(row)):
                    continue
                logger.info(f"reminding {name} of {row['what']}")
                tongue = f" in {person.language}" if person and person.language else ""
                await self._speak(
                    f"{name} is in the kitchen. Tell them{tongue}, in one or two short sentences "
                    f"and nothing else, this reminder with its day: {dated_line(row)}",
                    listen=NUDGE_LISTEN,
                )
                return
