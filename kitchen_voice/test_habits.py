#!/usr/bin/env python3
"""Does the diary hold, and does the nudge stay polite?

The valuable half is the nudging. Getting the store wrong loses a row; getting
the nudging wrong means an elderly man is asked about his medication three
times in a morning, which is the kind of failure that gets an assistant
unplugged rather than fixed.

So the conditions are all tested as blockers, one at a time: the wrong hour,
the dose already recorded, a nudge already sent, somebody mid-conversation.
Each one on its own has to be enough to keep it quiet.

    .venv/bin/python test_habits.py
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import sqlite3
import tempfile
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path

import yaml

import habits
import people

PROFILES = {
    "Grandpa": {
        "call_them": "Nonno",
        "relation": "Alex's father",
        "born": 1950,
        "greet": True,
        "routines": [
            {
                "what": "morning tablet",
                "between": "07:00-11:00",
                "remind": "Hai preso la pastiglia?",
            },
            # Tracked but never nagged about, because `remind` is absent.
            {"what": "breakfast", "between": "07:00-11:00"},
        ],
    },
    "Alex": {"call_them": "Alex"},
}


class FakePresence:
    def __init__(self, labels=()) -> None:
        self.labels = tuple(labels)


class Spy:
    """Stands in for the agent's `speak`, recording what it was asked to say."""

    def __init__(self) -> None:
        self.said: list[tuple[str, float | None]] = []

    async def __call__(self, instruction: str, listen: float | None = None) -> None:
        self.said.append((instruction, listen))


async def check_store() -> list[str]:
    bad = []
    await habits.record("Nonno", "morning tablet", "with coffee")

    # The whole reason for label_for: three spellings, one man, one history.
    for spelling in ("Nonno", "nonno", "Grandpa", "NONNO"):
        if not await habits.done_today(spelling, "morning tablet"):
            bad.append(f"{spelling!r} did not find the dose recorded minutes ago")

    # Substring matching, because this gets filled in by voice.
    if not await habits.done_today("Nonno", "tablet"):
        bad.append("'tablet' did not match 'morning tablet'")
    if await habits.done_today("Nonno", "breakfast"):
        bad.append("found a breakfast that was never recorded")
    if await habits.done_today("Alex", "morning tablet"):
        bad.append("one person's dose showed up under another's name")

    rows = await habits.history("Nonno", "tablet")
    if len(rows) != 1 or rows[0]["note"] != "with coffee":
        bad.append(f"history came back as {rows}")
    if rows and rows[0]["person"] != "Grandpa":
        bad.append(f"stored under {rows[0]['person']!r}, not Frigate's label")

    if await habits.record("Nonno", "   ") != {"error": "What was it they did?"}:
        bad.append("recorded a habit with no name")

    # An unknown person is still recorded. Refusing would lose the data.
    await habits.record("Someone New", "took a tablet")
    if not await habits.done_today("Someone New", "tablet"):
        bad.append("an unprofiled person could not be recorded")
    return bad


async def check_windows() -> list[str]:
    """A routine is due inside its hours and not outside them."""
    morning = people.Routine("pill", time(7, 0), time(11, 0), "take it")
    overnight = people.Routine("drops", time(22, 0), time(6, 0), "take them")
    today = date.today()
    cases = [
        (morning, time(9, 0), True),
        (morning, time(7, 0), True),
        (morning, time(11, 0), True),
        (morning, time(6, 59), False),
        (morning, time(18, 0), False),
        # A window that crosses midnight must not be read as an empty one.
        (overnight, time(23, 30), True),
        (overnight, time(2, 0), True),
        (overnight, time(12, 0), False),
    ]
    return [
        f"{routine.what} at {clock} should be due={want}"
        for routine, clock, want in cases
        if routine.now_due(datetime.combine(today, clock)) != want
    ]


async def check_nudge_is_once() -> list[str]:
    bad = []
    if not await habits.claim_nudge("Grandpa", "morning tablet"):
        bad.append("the first nudge of the day was refused")
    if await habits.claim_nudge("Grandpa", "morning tablet"):
        bad.append("nudged twice in one day")
    if not await habits.claim_nudge("Grandpa", "breakfast"):
        bad.append("a different routine was blocked by an unrelated nudge")
    if not await habits.claim_nudge("Alex", "morning tablet"):
        bad.append("one person's nudge blocked another's")
    return bad


async def check_sweep() -> list[str]:
    """Every condition on its own has to be enough to keep it quiet.

    A fresh database per case, because the first version of this shared one
    with the store tests and so the case that was supposed to speak was
    silenced by a dose another test had recorded. It read as a bug in the
    sweep and was a bug in the test.
    """
    bad = []
    inside = time(9, 0)
    outside = time(20, 0)

    def at(clock: time) -> None:
        people.Routine.now_due = lambda self, _=None: self.start <= clock <= self.end

    async def sweep(labels, *, clock=inside, busy=False, recorded=()):
        """One sweep, on a database nothing else has touched."""
        with tempfile.TemporaryDirectory() as tmp:
            habits.DB = Path(tmp) / "habits.db"
            at(clock)
            for who, what in recorded:
                await habits.record(who, what)
            spy = Spy()
            watcher = habits.Reminders(FakePresence(labels), spy, lambda: busy)
            if busy:
                # The conversation check lives in the watch loop, not the
                # sweep, so this has to go through the real loop to be tested.
                watcher.start()
                await asyncio.sleep(0)
                await watcher.stop()
            else:
                await watcher._sweep()
            return spy.said

    # The one case that should speak.
    said = await sweep(["Grandpa"])
    if len(said) != 1:
        bad.append(f"a due, unrecorded routine said {said}")
    elif "Hai preso la pastiglia?" not in said[0][0]:
        bad.append(f"the nudge did not carry the household's own words: {said[0][0]!r}")
    elif said[0][1] != habits.NUDGE_LISTEN:
        bad.append(f"the nudge opened the mic for {said[0][1]}, not {habits.NUDGE_LISTEN}")

    for why, said in [
        ("an empty kitchen", await sweep([])),
        ("somebody with no profile", await sweep(["Rosa"])),
        ("eight in the evening", await sweep(["Grandpa"], clock=outside)),
        ("a conversation in progress", await sweep(["Grandpa"], busy=True)),
        (
            "a dose already recorded",
            await sweep(["Grandpa"], recorded=[("Nonno", "morning tablet")]),
        ),
    ]:
        if said:
            bad.append(f"nudged {why}: {said}")

    # Twice in one day. Same database for both sweeps, which is the point.
    with tempfile.TemporaryDirectory() as tmp:
        habits.DB = Path(tmp) / "habits.db"
        at(inside)
        spy = Spy()
        watcher = habits.Reminders(FakePresence(["Grandpa"]), spy, lambda: False)
        await watcher._sweep()
        await watcher._sweep()
        if len(spy.said) != 1:
            bad.append(f"two sweeps produced {len(spy.said)} nudges, expected 1")

    # A routine with no `remind` is tracked and never nagged about. The pill
    # is pre-recorded so that breakfast is the only thing left to talk about.
    said = await sweep(["Grandpa"], recorded=[("Nonno", "morning tablet")])
    if any("breakfast" in instruction for instruction, _ in said):
        bad.append(f"nagged about a routine that asked not to be: {said}")
    return bad


def check_profile_extras() -> list[str]:
    """The fields the household just chose: greeting, and routines."""
    bad = []
    nonno = people.load()["Grandpa"]
    if not nonno.greet:
        bad.append("greet: true was not read")
    if people.load()["Alex"].greet:
        bad.append("greeting leaked to somebody who did not ask for it")
    if len(nonno.routines) != 2:
        bad.append(f"read {len(nonno.routines)} routines, expected 2")
    pill = next((r for r in nonno.routines if "tablet" in r.what), None)
    if not pill or pill.start != time(7, 0) or pill.end != time(11, 0):
        bad.append(f"the pill routine parsed as {pill}")
    if any(r.what == "breakfast" and r.remind for r in nonno.routines):
        bad.append("invented a reminder for a routine that had none")

    note = people.briefing(("Grandpa",)) or ""
    if "Greet Nonno by name" not in note:
        bad.append(f"the briefing withheld the greeting permission: {note!r}")
    if (people.briefing(("Alex",)) or "").count("greet"):
        bad.append("the briefing offered to greet somebody who did not opt in")

    # Unusable routines are dropped, not guessed at.
    broken = people._person("X", {"routines": [{"what": "pill", "between": "elevenish"}]})
    if broken.routines:
        bad.append(f"kept a routine with an unreadable window: {broken.routines}")
    if people._person("X", {"routines": [{"between": "07:00-08:00"}]}).routines:
        bad.append("kept a routine with no 'what'")
    # A single routine written without the YAML dash should still work.
    single = people._person("X", {"routines": {"what": "pill", "between": "7-8"}})
    if len(single.routines) != 1 or single.routines[0].end != time(8, 0):
        bad.append(f"a lone routine parsed as {single.routines}")
    return bad


async def check_paused() -> list[str]:
    """A paused routine keeps its words but never speaks, written or spoken."""
    bad = []
    real_profiles, real_db = people.PROFILES, habits.DB
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        people.PROFILES = home / "people.yaml"
        # Written by hand, not dumped, because the dumper quotes the YAML
        # booleans and so would hide a key that a person typing it would not.
        people.PROFILES.write_text(
            "\"Grandpa\":\n  call_them: Nonno\n  routines:\n"
            "    - what: morning tablet\n      between: \"07:00-11:00\"\n"
            "      remind: Hai preso la pastiglia?\n      paused: true\n"
            "    - what: breakfast\n      between: \"07:00-11:00\"\n"
        )
        people.load()
        habits.DB = home / "habits.db"
        try:
            pill = next(r for r in people.load()["Grandpa"].routines if "tablet" in r.what)
            if not pill.off or pill.remind != "Hai preso la pastiglia?":
                bad.append(f"paused: true was not read, or lost the reminder: {pill}")
            if any(r.off for r in people._person("X", {"routines": [{"what": "a", "between": "7-8", "paused": "no"}]}).routines):
                bad.append("a non-boolean paused paused a routine")
            if any("tablet" in r.what for r in habits.routines_for("Grandpa")):
                bad.append("a paused routine is still handed to the reminders")
            if not any("tablet" in r.what for r in habits.routines_for("Grandpa", paused=True)):
                bad.append("asking for paused routines did not return it")
            if "tablet" in habits.routines_note("Grandpa"):
                bad.append("the wake briefing names a paused routine")
            listed = {r["what"]: r for r in habits.list_routines("Nonno")}
            if "paused" not in listed.get("morning tablet", {}):
                bad.append(f"reading routines back does not say it is paused: {listed}")
            if "paused" in listed.get("breakfast", {}):
                bad.append("the routine left on was reported as paused")

            people.Routine.now_due = lambda self, _=None: True
            spy = Spy()
            await habits.Reminders(FakePresence(["Grandpa"]), spy, lambda: False)._sweep()
            if spy.said:
                bad.append(f"a paused routine was reminded about: {spy.said}")

            habits.set_routine("Nonno", "walk", "16-18", "Andiamo a camminare?", "test")
            if habits.pause_routine("Nonno", "walk", True) != {"ok": True, "for": "Grandpa", "what": "walk", "off": True}:
                bad.append("pausing a spoken routine did not report it")
            if any(r.what == "walk" for r in habits.routines_for("Grandpa")):
                bad.append("a paused spoken routine is still active")
            if "error" not in habits.pause_routine("Nonno", "swim", True):
                bad.append("pausing a routine that does not exist did not say so")
            habits.set_routine("Nonno", "walk", "16-19", "Andiamo a camminare?", "test")
            if not any(r.what == "walk" for r in habits.routines_for("Grandpa")):
                bad.append("setting a paused routine again by voice did not switch it back on")

            # A habits.db from before pausing existed gets the column, rows intact.
            old = home / "old.db"
            with closing(sqlite3.connect(old)) as db, db:
                db.execute("CREATE TABLE routines (id INTEGER PRIMARY KEY, person TEXT NOT NULL, what TEXT NOT NULL,"
                           " start TEXT NOT NULL, finish TEXT NOT NULL, remind TEXT, set_by TEXT NOT NULL, at TEXT NOT NULL)")
                db.execute("INSERT INTO routines (person, what, start, finish, remind, set_by, at)"
                           " VALUES ('Grandpa', 'tea', '15:00', '16:00', NULL, 'test', '2026-01-01')")
            habits.DB = old
            if [r.what for r in habits.routines_for("Grandpa") if r.spoken] != ["tea"]:
                bad.append("an older habits.db lost its spoken routines when upgraded")
        finally:
            people.PROFILES, habits.DB = real_profiles, real_db
            people.load()
    return bad


async def main() -> int:
    due_at = datetime.now().replace(hour=9, minute=0)
    print(f"pretending it is {due_at:%H:%M}\n")

    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        habits.DB = home / "habits.db"
        people.PROFILES = home / "people.yaml"
        people.PROFILES.write_text(yaml.safe_dump(PROFILES, allow_unicode=True))
        people.load()

        real_now_due = people.Routine.now_due
        failures = 0
        try:
            for name, check in [
                ("profile extras", check_profile_extras),
                ("windows", check_windows),
                ("store", check_store),
                ("nudge once a day", check_nudge_is_once),
                ("sweep conditions", check_sweep),
                ("paused routines", check_paused),
            ]:
                result = check()
                problems = await result if asyncio.iscoroutine(result) else result
                failures += len(problems)
                print(f"{name}: {'PASS' if not problems else 'FAIL'}")
                for problem in problems:
                    print(f"  - {problem}")
        finally:
            people.Routine.now_due = real_now_due

    print("\nall good" if not failures else f"\n{failures} problem(s)")
    return 1 if failures else 0


raise SystemExit(asyncio.run(main()))
