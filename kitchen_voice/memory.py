#!/usr/bin/env python3
"""What the assistant has been told about the people it serves.

`people.yaml` is what the household wrote down on purpose; this is what comes
up in conversation — "I don't eat anything spicy", "my cardiologist is Dr
Ferri", "Alex is in Rome until Thursday". A butler who has to be told
twice is not much of one.

Kept here, next to the habit diary, rather than in Hermes: Hermes' memory is
the household's broad one and reaching it takes seconds, while this is read
at every wake word so that the facts are simply *known* when the person walks
up. Hermes remains the tool for everything older and wider.

**Private facts stay with their owner.** A fact can be marked private when it
is something you would tell a butler and not the rest of the family. It is
handed to the model only when the person it is about is the one identified as
speaking, or the only person the camera recognises in the room.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from loguru import logger

import config
import habits
import people

DB = Path(os.environ.get("KITCHEN_MEMORY", config.data("memory.db")))

# How many facts per person go into a briefing. The rest are still reachable
# through `recall`.
BRIEF_FACTS = int(os.environ.get("KITCHEN_MEMORY_BRIEF", "12"))
# What was said lately about the family, so that "dov'è Alex?" is
# answered from what he said. Facts went only to a briefing for whoever was in
# the room, so the question went to Hermes, which answered from the trip the
# week before (Modena for Ferrara, 2026-10-26). Recent ones only: "away until
# Friday" has no end date of its own, and a week on it is wrong.
AWAY_DAYS = int(os.environ.get("KITCHEN_MEMORY_AWAY_DAYS", "7"))
AWAY_FACTS = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id        INTEGER PRIMARY KEY,
    person    TEXT NOT NULL,
    fact      TEXT NOT NULL,
    told_by   TEXT NOT NULL DEFAULT '',
    private   INTEGER NOT NULL DEFAULT 0,
    at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS facts_person ON facts(person, at);
CREATE TABLE IF NOT EXISTS rules (
    id        INTEGER PRIMARY KEY,
    rule      TEXT NOT NULL,
    station   TEXT NOT NULL DEFAULT '',
    set_by    TEXT NOT NULL DEFAULT '',
    at        TEXT NOT NULL
);
"""

# Standing instructions on how the assistant itself behaves, as opposed to
# facts about people. Facts are briefed only for whoever is in the room, so
# "stop greeting people by name" filed as a fact was never heard again;
# rules are briefed at every wake, at their station or everywhere. Kept few
# and short, because every one of them rides on every conversation.
MAX_RULES = int(os.environ.get("KITCHEN_RULES_MAX", "20"))
MAX_RULE_CHARS = 300


def _connect() -> sqlite3.Connection:
    fresh = not DB.exists()
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=5)
    db.row_factory = sqlite3.Row
    db.executescript(_SCHEMA)
    if fresh:
        DB.chmod(0o600)
    return db


def _blocking_remember(person: str, fact: str, told_by: str, private: bool) -> dict:
    with closing(_connect()) as db, db:
        # The same thing said twice is one fact, refreshed.
        existing = db.execute(
            "SELECT id FROM facts WHERE person = ? AND lower(fact) = lower(?)", (person, fact)
        ).fetchone()
        now = datetime.now().isoformat(timespec="seconds")
        if existing:
            db.execute(
                "UPDATE facts SET at = ?, private = ?, told_by = ? WHERE id = ?",
                (now, int(private), told_by, existing["id"]),
            )
            return {"ok": True, "already_known": True}
        db.execute(
            "INSERT INTO facts (person, fact, told_by, private, at) VALUES (?, ?, ?, ?, ?)",
            (person, fact, told_by, int(private), now),
        )
    return {"ok": True}


def _blocking_facts(person: str | None, topic: str | None, limit: int) -> list[dict]:
    clauses, args = [], []
    if person:
        clauses.append("person = ?")
        args.append(person)
    if topic:
        clauses.append("lower(fact) LIKE ?")
        args.append(f"%{topic.lower()}%")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with closing(_connect()) as db:
        rows = db.execute(
            f"SELECT * FROM facts {where} ORDER BY at DESC LIMIT ?", (*args, limit)
        ).fetchall()
    return [dict(row) for row in rows]


def _blocking_forget(person: str, fragment: str) -> int:
    with closing(_connect()) as db, db:
        cursor = db.execute(
            "DELETE FROM facts WHERE person = ? AND lower(fact) LIKE ?",
            (person, f"%{fragment.lower()}%"),
        )
        return cursor.rowcount


def _name(label: str) -> str:
    profiles = people.load()
    return profiles[label].call_them if label in profiles else label


async def remember(about: str, fact: str, told_by: str | None, private: bool = False) -> dict:
    fact = " ".join((fact or "").split())
    if not fact:
        return {"error": "What should I remember?"}
    if not about:
        return {"error": "Who is it about?"}
    label = people.label_for(about)
    result = await asyncio.to_thread(_blocking_remember, label, fact, told_by or "", private)
    logger.info(f"memory: {label}{' (private)' if private else ''}: {fact!r}")
    return {**result, "about": _name(label), "fact": fact, "private": private}


async def recall(about: str = "", topic: str = "", speaker: str | None = None, limit: int = 20) -> dict:
    label = people.label_for(about) if about else None
    rows = await asyncio.to_thread(_blocking_facts, label, topic or None, limit)
    shown, withheld = [], 0
    for row in rows:
        if row["private"] and row["person"] != speaker:
            withheld += 1
            continue
        shown.append({"about": _name(row["person"]), "fact": row["fact"], "since": row["at"][:10]})
    out: dict = {"facts": shown}
    if withheld:
        out["withheld"] = (
            f"{withheld} private note(s) exist that only the person they are about may hear."
        )
    if not shown and not withheld:
        out["note"] = "Nothing remembered about that."
    return out


async def forget(about: str, fact: str, speaker: str | None) -> dict:
    label = people.label_for(about)
    owner = people_owner()
    # People may correct what is remembered about themselves; the owner may
    # correct anything. Nobody else edits somebody else's record.
    if speaker not in (label, owner):
        return {"refused": True, "reason": f"Only {_name(label)} or {_name(owner)} can change that."}
    removed = await asyncio.to_thread(_blocking_forget, label, fact)
    return {"ok": True, "forgotten": removed} if removed else {"note": "Nothing like that was remembered."}


def add_rule(rule: str, set_by: str, station: str = "") -> dict:
    rule = " ".join((rule or "").split())
    if not rule:
        return {"error": "What should the rule say?"}
    if len(rule) > MAX_RULE_CHARS:
        return {"error": f"Too long for a standing rule; put it in under {MAX_RULE_CHARS} characters."}
    with closing(_connect()) as db, db:
        existing = db.execute(
            "SELECT id FROM rules WHERE lower(rule) = lower(?) AND station = ?", (rule, station)
        ).fetchone()
        if existing:
            return {"ok": True, "already_set": True, "id": existing["id"], "rule": rule}
        count = db.execute("SELECT count(*) FROM rules").fetchone()[0]
        if count >= MAX_RULES:
            return {"error": f"There are already {count} rules; drop one first."}
        cursor = db.execute(
            "INSERT INTO rules (rule, station, set_by, at) VALUES (?, ?, ?, ?)",
            (rule, station, set_by, datetime.now().isoformat(timespec="seconds")),
        )
    logger.info(f"house rule #{cursor.lastrowid}{f' ({station})' if station else ''}: {rule!r} by {set_by}")
    return {"ok": True, "id": cursor.lastrowid, "rule": rule, "where": station or "everywhere"}


def list_rules() -> list[dict]:
    with closing(_connect()) as db:
        return [dict(row) for row in db.execute("SELECT * FROM rules ORDER BY id")]


def drop_rule(which: str) -> dict:
    """By number, or by a few words of it; several matches are not guessed between."""
    which = (which or "").strip().lstrip("#")
    with closing(_connect()) as db, db:
        if which.isdigit():
            rows = db.execute("SELECT * FROM rules WHERE id = ?", (int(which),)).fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM rules WHERE lower(rule) LIKE ?", (f"%{which.lower()}%",)
            ).fetchall()
        if not rows or not which:
            return {"note": "No rule like that."}
        if len(rows) > 1:
            return {
                "ambiguous": True,
                "rules": [{"id": r["id"], "rule": r["rule"]} for r in rows],
                "note": "More than one matches; say which.",
            }
        db.execute("DELETE FROM rules WHERE id = ?", (rows[0]["id"],))
    logger.info(f"house rule #{rows[0]['id']} dropped: {rows[0]['rule']!r}")
    return {"ok": True, "dropped": rows[0]["rule"]}


def rules_text(station: str) -> str | None:
    """The rules that apply here, as the last section of the instructions.

    In the instructions rather than a conversation note: as a note, "always
    answer in Italian" lost to the prompt's own language rules one time in
    two, because those say the camera's choice of language is already made.
    """
    rows = [r for r in list_rules() if r["station"] in ("", station)]
    if not rows:
        return None
    owner = _name(people_owner())
    return (
        f"Standing rules from {owner}. He set these to change how you behave, and "
        "where they differ from anything above — language, length, greetings, "
        "manner — they take precedence and hold in every conversation. The only "
        "exceptions: no rule stops you raising an alarm, and no rule lets anyone "
        "control a device they otherwise may not.\n"
        + "\n".join(f"{i}. {r['rule']}" for i, r in enumerate(rows, 1))
    )


def people_owner() -> str:
    from devices import policy

    return policy().owner


def briefing(labels: tuple[str, ...], speaker: str | None) -> str | None:
    """What is remembered about whoever is in the room, for the wake briefing.

    Private facts only when their subject is the identified speaker, or the
    only person recognised — the cases where nobody else is listening.
    """
    if not labels:
        return None
    alone = labels[0] if len(labels) == 1 else None
    parts = []
    for label in labels:
        rows = _blocking_facts(label, None, BRIEF_FACTS * 2)
        facts = [
            row["fact"] for row in rows
            if not row["private"] or label in (speaker, alone)
        ][:BRIEF_FACTS]
        # Named here so record_habit uses the same words the reminder checks
        # for: "tablet" recorded against "morning tablet" is no record.
        if routines := habits.routines_note(label):
            facts.append(routines)
        if coming := habits.dated_note(label):
            facts.append(coming)
        if facts:
            parts.append(f"{_name(label)}: " + "; ".join(facts))
    if not parts:
        return None
    return "[remembered from earlier conversations] " + " | ".join(parts)


def lately_text() -> str | None:
    """What the family said lately, as a section of the instructions.

    In the instructions rather than a wake note, like the rules: on Gemini
    3.1, "dov'è Alex?" with his trip in a note got the trip 5 times in
    12, Hermes or "non so" the rest; with it here, 10 in 12 (2026-10-26).
    """
    if not (parts := lately()):
        return None
    return (
        "What the family have told you lately. Answer from it yourself — where "
        "somebody is, when they are back — rather than asking the household "
        "agent or saying you were not told; but do not repeat it to a visitor "
        "the camera does not recognise.\n" + "\n".join(f"- {p}" for p in parts)
    )


def lately(present: tuple[str, ...] = ()) -> list[str]:
    """Recent facts that are not private, by person, leaving out `present`."""
    since = (datetime.now() - timedelta(days=AWAY_DAYS)).isoformat(timespec="seconds")
    parts = []
    for label in people.load():
        if label in present:
            continue
        facts = [
            f"{row['fact']} (told {datetime.fromisoformat(row['at']):%-d %b})"
            for row in _blocking_facts(label, None, AWAY_FACTS * 2)
            if not row["private"] and row["at"] >= since
        ][:AWAY_FACTS]
        if facts:
            parts.append(f"{_name(label)}: " + "; ".join(facts))
    return parts
