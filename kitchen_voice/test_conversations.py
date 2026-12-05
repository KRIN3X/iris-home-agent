#!/usr/bin/env python3
"""Checks for the kept conversations: recording, the tiers, and the reports.

    ./.venv/bin/python test_conversations.py

No network: the summarising model is a function here, and the databases are
temporary files.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import sqlite3
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import conversations
import habits
import roles
import tools
from people import spoken_names
from speaker import Speaker

passed = failed = 0
NONNO, ALEX = "Grandpa", "Alex"


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def fresh(box: Path) -> None:
    conversations.DB = box / f"c{datetime.now():%H%M%S%f}.db"
    habits.DB = box / f"h{datetime.now():%H%M%S%f}.db"


class Clock:
    def __init__(self, at: datetime) -> None:
        self.at = at
        self.mono = 1000.0

    def tick(self, seconds: float) -> None:
        self.at += timedelta(seconds=seconds)
        self.mono += seconds


def use(clock: Clock) -> None:
    conversations._now = lambda: clock.at
    conversations._clock = lambda: clock.mono


def voice(*labels: str | None):
    """Speakers in turn, the last repeated."""
    queue = list(labels)

    async def identify() -> Speaker:
        label = queue.pop(0) if len(queue) > 1 else queue[0]
        return Speaker(label, "voice" if label else "unknown", "test")

    return identify


def rows(sql: str, *args) -> list[tuple]:
    with sqlite3.connect(conversations.DB) as db:
        return db.execute(sql, args).fetchall()


async def one_conversation(clock: Clock, who: list[str | None], said: list[tuple[str, str]],
                           present=()) -> None:
    """`said` is (kind, text): kind "p" heard from a person, "i" said by Iris,
    "+" the person's last utterance growing."""
    recorder = conversations.Recorder("kitchen", identify=voice(*who), present=lambda: tuple(present))
    for kind, text in said:
        clock.tick(5)
        if kind == "i":
            recorder.said(text)
        else:
            recorder.heard(text)
        await asyncio.sleep(0)
    await recorder.end()


async def recording(box: Path) -> None:
    print("\nrecording a conversation")
    fresh(box)
    clock = Clock(datetime(2026, 10, 20, 9, 0))
    use(clock)
    await one_conversation(clock, [NONNO], [
        ("p", "Dimmi le notizie di oggi."),
        ("i", "A Torino  oggi ci sono proteste."),
        ("p", "Prosegui"),
        ("+", "Prosegui con lo sport"),
        ("i", "Il Turin ha vinto."),
    ])
    lines = rows("SELECT who, text FROM lines ORDER BY at, id")
    check("both sides, in order, a growing utterance kept once", lines, [
        (NONNO, "Dimmi le notizie di oggi."),
        ("Iris", "A Torino oggi ci sono proteste."),
        (NONNO, "Prosegui con lo sport"),
        ("Iris", "Il Turin ha vinto."),
    ])
    check("sealed with who took part", rows("SELECT people, ended IS NOT NULL FROM conversations"),
          [(NONNO, 1)])

    await one_conversation(clock, [None], [("p", "Ciao, chi sei?"), ("i", "Sono Iris.")])
    check("nobody recognised: dropped, lines and all",
          (len(rows("SELECT id FROM conversations")), len(rows("SELECT id FROM lines"))), (1, 4))

    await one_conversation(clock, [None], [("i", "Buongiorno Nonno, sono le otto.")], present=[NONNO])
    check("only Iris spoke: kept for whoever the camera knew was there",
          rows("SELECT people FROM conversations ORDER BY id")[-1], (NONNO,))

    await one_conversation(clock, [ALEX, NONNO], [
        ("p", "Iris, che tempo fa?"), ("i", "Sole."), ("p", "Grazie Iris."), ("i", "Prego."),
    ])
    check("two people: both take part",
          rows("SELECT people FROM conversations ORDER BY id")[-1], (f"{ALEX},{NONNO}",))

    recorder = conversations.Recorder("kitchen", identify=voice(NONNO), present=lambda: (NONNO,))
    recorder.heard("Che ore sono?")
    clock.tick(5)
    recorder.said("Sono le dieci.")
    await asyncio.sleep(0.05)
    clock.tick(conversations.CONVERSATION_GAP + 60)
    recorder.said("Il timer della pasta è finito.")
    await recorder.end()
    check("a long silence in between starts another conversation",
          len(rows("SELECT id FROM conversations")), 5)

    recorder = conversations.Recorder("kitchen", identify=voice(ALEX))
    recorder.heard("Tell Nonno I'm at the shop.")
    clock.tick(5)
    recorder.said("Very well.")
    await recorder.end()
    clock.tick(3)
    recorder.heard("Sign off.")
    clock.tick(1)
    recorder.said("Goodbye, sir.")
    await recorder.end()
    check("a farewell just after it closed still belongs to it",
          (len(rows("SELECT id FROM conversations")),
           [r[0] for r in rows("SELECT text FROM lines WHERE conversation = (SELECT max(id) FROM conversations) ORDER BY at, id")]),
          (6, ["Tell Nonno I'm at the shop.", "Very well.", "Sign off.", "Goodbye, sir."]))
    clock.tick(conversations.REOPEN_WITHIN + 5)
    recorder.heard("Iris, che ore sono?")
    await recorder.end()
    check("but not one well after", len(rows("SELECT id FROM conversations")), 7)


DAY_TEXT = "summary of {who} on {day}"


def fake_chat(prompts: list[str]):
    def chat(prompt: str) -> str:
        prompts.append(prompt)
        if "Fold them into one summary of the week" in prompt:
            return "a week"
        if "Answer Alex" in prompt:
            return "He has been well."
        return "a day"

    return chat


async def tiers(box: Path) -> None:
    print("\nthe tiers: word for word, days, weeks")
    fresh(box)
    today = date(2026, 10, 25)
    # A conversation with Nonno every day for 120 days, Alex on Sundays.
    for back in range(120, -1, -1):
        day = today - timedelta(days=back)
        clock = Clock(datetime.combine(day, datetime.min.time()) + timedelta(hours=9))
        use(clock)
        await one_conversation(clock, [NONNO], [("p", f"Buongiorno {day}"), ("i", "Buongiorno.")])
        if day.weekday() == 6:
            await one_conversation(clock, [ALEX], [("p", "Ciao"), ("i", "Ciao.")])

    prompts: list[str] = []
    done = conversations.upkeep(today, fake_chat(prompts))
    days_past = 120
    sundays = sum(1 for b in range(1, 121) if (today - timedelta(days=b)).weekday() == 6)
    check("every finished day summarised for each person in it, not today",
          done["day_summaries"], days_past + sundays)
    check("a day's prompt has the day's words, Iris's included",
          any(f"Buongiorno {today - timedelta(days=3)}" in p and "Iris] Buongiorno." in p
              for p in prompts), True)
    kept_text = sorted({r[0][:10] for r in rows("SELECT started FROM conversations")})
    check(f"full text kept for {conversations.FULL_DAYS} days back, today included",
          (kept_text[0], kept_text[-1]),
          ((today - timedelta(days=conversations.FULL_DAYS)).isoformat(), today.isoformat()))
    cutoff = today - timedelta(days=conversations.DAY_SUMMARY_DAYS)
    day_starts = sorted(r[0] for r in rows("SELECT start FROM summaries WHERE person = ? AND kind = 'day'", NONNO))
    first_monday_kept = cutoff - timedelta(days=cutoff.weekday())
    check("day summaries kept until their whole week is past 90 days",
          day_starts[0], first_monday_kept.isoformat())
    weeks = rows("SELECT start, until, text FROM summaries WHERE person = ? AND kind = 'week' ORDER BY start", NONNO)
    check("older days folded into weeks, Monday to Sunday",
          all(date.fromisoformat(s).weekday() == 0 and
              (date.fromisoformat(u) - date.fromisoformat(s)).days == 7 for s, u, _ in weeks), True)
    check("the weeks reach up to the day summaries", weeks[-1][1], first_monday_kept.isoformat())
    check("and nothing is summarised twice",
          conversations.upkeep(today, fake_chat([])),
          {"day_summaries": 0, "conversations_dropped": 0, "weeks_folded": 0, "audio_dropped": 0})

    stuff = conversations.material(NONNO, 7, today)
    check("a week's report material: the words themselves, all seven days",
          (stuff.count("(word for word)"), "(summary)" in stuff), (7, False))
    stuff = conversations.material(NONNO, 30, today)
    check("a month's: words for the last week, summaries before",
          (stuff.count("(word for word)"), stuff.count("(summary)") >= 22), (8, True))
    check("Alex's conversations are not in Nonno's material", "Ciao" in stuff, False)
    stuff = conversations.material(NONNO, 120, today)
    check("four months: weeks for the oldest", "Week of" in stuff, True)


async def reports(box: Path) -> None:
    print("\nreports")
    fresh(box)
    today = datetime.now()
    clock = Clock(today.replace(hour=8, minute=0, second=0, microsecond=0))
    use(clock)
    await one_conversation(clock, [NONNO], [("p", "Mi fa male il ginocchio oggi."), ("i", "Mi dispiace.")])
    await habits.record(NONNO, "morning tablet")
    prompts: list[str] = []
    got = await conversations.report(NONNO, "How has he been?", 7, chat=fake_chat(prompts))
    check("the report is the model's analysis", (got["report"], got["about"], got["days"]),
          ("He has been well.", spoken_names((NONNO,))[0], 7))
    check("built from his own words", "Mi fa male il ginocchio oggi." in prompts[0], True)
    check("and the diary", "morning tablet" in prompts[0], True)
    got = await conversations.report(ALEX, "", 7, chat=fake_chat([]))
    check("nothing kept: says so rather than invent", "no conversations" in got["report"], True)

    real = conversations.report
    asked: list[str] = []

    async def report(person, question, days=7, chat=None):
        asked.append(person)
        return {"report": "fine", "about": "Nonno", "days": days}

    conversations.report = report
    try:
        def hands(label):
            return tools.KitchenTools(
                notify=lambda **_: None, speak=lambda *_a, **_k: asyncio.sleep(0),
                working=lambda _: None, identify=lambda: _speaker(label),
            )

        async def _speaker(label):
            return Speaker(label, "voice" if label else "unknown", "test")

        got = await hands(ALEX).conversation_report("Nonno", "how has he been?")
        check("Alex may ask about Nonno", (got.get("report"), asked), ("fine", [NONNO]))
        got = await hands(NONNO).conversation_report("Alex")
        check("Nonno may not ask about Alex", got.get("refused"), True)
        got = await hands(NONNO).conversation_report("me")
        check("but may ask about himself", (got.get("report"), asked[-1]), ("fine", NONNO))
        got = await hands(None).conversation_report("Nonno")
        check("an unknown voice may not ask", got.get("refused"), True)
        check("and Iris says why, and where Alex can ask",
              roles.OWNER_ROOM in got.get("reason", ""), True)
    finally:
        conversations.report = real


async def recall(box: Path) -> None:
    print("\nthe last conversations, for the next one to pick up from")
    from bot import is_sign_off

    conversations.RECALL = box / "recall.json"
    clock = Clock(datetime(2026, 10, 30, 23, 21))
    use(clock)

    async def talk(station: str, who: list[str | None], said: list[tuple[str, str]]) -> None:
        kept = conversations.Recall(station, identify=voice(*who), skip=is_sign_off)
        for kind, text in said:
            clock.tick(5)
            kept.said(text) if kind == "i" else kept.heard(text)
            await asyncio.sleep(0)
        await kept.end()

    # 2026-10-30 23:21, bedroom: the read-back was cut, the service restarted,
    # and "as I was saying before" at 23:32 had nothing to go on.
    await talk("bedroom", [ALEX], [
        ("p", "Can you remind Rosa"),
        ("+", "Can you remind Rosa to make my dad eat more fiber?"),
        ("i", "I'll tell Rosa to make sure Nonno eats more fibre. Is that right?"),
        ("p", "Bye."),
        ("i", "Goodbye."),
    ])
    clock.tick(600)
    note = conversations.recall_text("bedroom", (ALEX,))
    check("the next conversation is told what was said", "make my dad eat more fiber" in note, True)
    check("both sides", "[23:21 Iris] I'll tell Rosa" in note, True)
    check("with how long ago", "ended 10 min ago" in note, True)
    check("but not the farewells", ("Bye." in note, "Goodbye." in note), (False, False))
    check("the utterance once, whole", note.count("Can you remind Rosa"), 1)
    check("it is kept on disk, for the next session", conversations.RECALL.exists(), True)
    check("readable by the service only", oct(conversations.RECALL.stat().st_mode & 0o777), "0o600")
    check("only at that device", conversations.recall_text("kitchen", (ALEX,)), "")

    await talk("kitchen", [NONNO], [("p", "Ho mangiato la pasta."), ("i", "Ottimo, Nonno.")])
    check("Nonno's is told to Nonno", "Ho mangiato la pasta" in conversations.recall_text("kitchen", (NONNO,)), True)
    check("never to somebody who was not in it",
          conversations.recall_text("kitchen", (ALEX,)), "")
    check("nor with them in the room",
          conversations.recall_text("kitchen", (NONNO, "Rosa")), "")
    check("nor to nobody in particular", conversations.recall_text("kitchen", ()), "")
    await talk("kitchen", [None], [("p", "Chi sei?"), ("i", "Sono Iris.")])
    check("one with nobody recognised in it is not told",
          "Chi sei" in conversations.recall_text("kitchen", (NONNO,)), False)

    for n in range(4):
        await talk("bedroom", [ALEX], [("p", f"question {n}"), ("i", f"answer {n}")])
    note = conversations.recall_text("bedroom", (ALEX,))
    check("only the last three", [f"question {n}" in note for n in range(4)], [False, True, True, True])
    clock.tick(conversations.RECALL_HOURS * 3600 + 60)
    check("and none from hours ago", conversations.recall_text("bedroom", (ALEX,)), "")


async def main() -> int:
    with tempfile.TemporaryDirectory() as box:
        await recording(Path(box))
        await tiers(Path(box))
        await reports(Path(box))
        await recall(Path(box))
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
