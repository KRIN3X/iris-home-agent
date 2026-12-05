#!/usr/bin/env python3
"""What was said in the kitchen, kept so Alex can ask how somebody has been.

Alex wants to know how Nonno is doing from his own words: what he talked
about, how he sounded, what worried him, what changed. Facts (memory.py) keep
what somebody asked Iris to remember; this keeps the conversations themselves.

**Kept in three tiers, each smaller than the last:**

- every conversation word for word, both sides, for `FULL_DAYS` (7) days;
- then one summary per person per day, for `DAY_SUMMARY_DAYS` (90) days;
- then one summary per person per week, kept for good.

Each day is summarised the night after, while its full text is still here, so
the summaries exist well before the text goes. A week is folded from its day
summaries once all seven are past the 90 days.

**Only where the station keeps them** (`keep_conversations` in stations.yaml:
the kitchen). Each line the person said carries the audio it was heard from
(the `audio` table, `AUDIO_DAYS`), so Alex can listen back and say who
it really was (voice_review.py; asked for on 2026-10-31). A conversation with
nobody recognised is kept for that review when it has audio, and goes with
the rest after FULL_DAYS; with neither, it is dropped when it ends. Reports go
to Alex, or to the person they are about; see `report`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
import urllib.request
from collections.abc import Awaitable, Callable
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

from loguru import logger

import config
import habits
from house import secret, voice_model
from people import spoken_names
import roles

DB = Path(os.environ.get("KITCHEN_CONVERSATIONS", config.data("conversations.db")))

FULL_DAYS = int(os.environ.get("KITCHEN_CONVERSATIONS_FULL_DAYS", "7"))
# The audio of each line; never longer than its text is kept.
AUDIO_DAYS = min(FULL_DAYS, int(os.environ.get("KITCHEN_CONVERSATIONS_AUDIO_DAYS", str(FULL_DAYS))))
# A line's audio is the turns that ended from this long before its first
# transcribed words up to AUDIO_AFTER past its last. Not up to when it was
# written: that is when the next utterance arrives, by which time the turn
# that said it has ended too, and two turns went onto one line (2026-10-31
# 17:03, "store" and "bathroom"). Gemini transcribes a turn once it has
# ended, so its words come after it.
AUDIO_BEFORE = 15.0
AUDIO_AFTER = 0.3
DAY_SUMMARY_DAYS = int(os.environ.get("KITCHEN_CONVERSATIONS_DAY_SUMMARY_DAYS", "90"))
# A gap this long between lines starts a new conversation even if the wake
# gate never closed in between (an announcement nobody answered, say).
CONVERSATION_GAP = 300.0
# The farewell and her reply often land just after the conversation has
# closed; within this long, they still belong to it.
REOPEN_WITHIN = 20.0
UPKEEP_EVERY = 3600.0

PROVIDER = voice_model()
MODEL = os.environ.get(
    "KITCHEN_SUMMARY_MODEL", "gemini-flash-latest" if PROVIDER == "gemini" else "gpt-5.4-mini"
)
# Iris reading out the news is most of the words and none of the insight:
# what matters is what the person said and that she was telling them the news.
IRIS_CHARS = 240
# Enough for a long day of talk; beyond it the oldest lines of the day go.
PROMPT_CHARS = 120_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id        INTEGER PRIMARY KEY,
    station   TEXT NOT NULL,
    started   TEXT NOT NULL,
    ended     TEXT,
    people    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS conversations_started ON conversations(started);
CREATE TABLE IF NOT EXISTS lines (
    id            INTEGER PRIMARY KEY,
    conversation  INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    at            TEXT NOT NULL,
    who           TEXT NOT NULL,
    text          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS lines_conversation ON lines(conversation, at);
CREATE TABLE IF NOT EXISTS audio (
    line      INTEGER PRIMARY KEY REFERENCES lines(id) ON DELETE CASCADE,
    rate      INTEGER NOT NULL,
    seconds   REAL NOT NULL,
    pcm       BLOB NOT NULL,
    vector    BLOB,
    heard_as  TEXT,
    scores    TEXT,
    learned   TEXT,
    label     TEXT,
    labelled  TEXT,
    trained   TEXT,
    note      TEXT
);
CREATE TABLE IF NOT EXISTS summaries (
    person         TEXT NOT NULL,
    kind           TEXT NOT NULL,
    start          TEXT NOT NULL,
    until          TEXT NOT NULL,
    text           TEXT NOT NULL,
    conversations  INTEGER NOT NULL DEFAULT 0,
    made           TEXT NOT NULL,
    PRIMARY KEY (person, kind, start)
);
"""

IRIS = "Iris"
SOMEONE = "?"


def _now() -> datetime:
    return datetime.now()


def _clock() -> float:
    return time.monotonic()


def _connect() -> sqlite3.Connection:
    fresh = not DB.exists()
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(_SCHEMA)
    if fresh:
        DB.chmod(0o600)
    return db


def _stamp(at: datetime) -> str:
    return at.isoformat(timespec="seconds")


# -- recording ----------------------------------------------------------------


def _open(station: str, at: datetime) -> int:
    with closing(_connect()) as db, db:
        return db.execute(
            "INSERT INTO conversations (station, started) VALUES (?, ?)", (station, _stamp(at))
        ).lastrowid


def _add(conversation: int, at: datetime, who: str, text: str, turns: list | None = None) -> int:
    """One line, and the audio it was heard from if `turns` (the voice tap's
    turns, speaker.Turn) has any."""
    with closing(_connect()) as db, db:
        line = db.execute(
            "INSERT INTO lines (conversation, at, who, text) VALUES (?, ?, ?, ?)",
            (conversation, _stamp(at), who, text),
        ).lastrowid
        if turns:
            db.execute(
                "INSERT INTO audio (line, rate, seconds, pcm, vector, heard_as, scores, learned) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                _audio_row(line, turns),
            )
        return line


def _audio_row(line: int, turns: list) -> tuple:
    rate = turns[0].rate
    pcm = b"".join(t.pcm for t in turns if t.rate == rate)
    # Several turns can be transcribed as one line, a cough or the radio
    # among them; the longest that was embedded stands for the line.
    embedded = [t for t in turns if t.vector is not None]
    one = max(embedded, key=lambda t: len(t.pcm)) if embedded else None
    vector = one.vector.astype("float32").tobytes() if one is not None else None
    scores = json.dumps({k: round(v, 3) for k, v in one.scores.items()}) if one is not None and one.scores else None
    heard_as = one.label if one is not None else None
    learned = next((t.learned for t in turns if t.learned), None)
    return (line, rate, round(len(pcm) / 2 / rate, 2), pcm, vector, heard_as, scores, learned)


def _close(conversation: int, at: datetime, people: set[str]) -> bool:
    """Seal a conversation; False if it was dropped for having nobody in it
    and no audio to review."""
    with closing(_connect()) as db, db:
        if not people and not db.execute(
            "SELECT 1 FROM audio a JOIN lines l ON l.id = a.line WHERE l.conversation = ? LIMIT 1",
            (conversation,),
        ).fetchone():
            db.execute("DELETE FROM conversations WHERE id = ?", (conversation,))
            return False
        db.execute(
            "UPDATE conversations SET ended = ?, people = ? WHERE id = ?",
            (_stamp(at), ",".join(sorted(people)), conversation),
        )
        return True


class Recorder:
    """One session's conversations, line by line, as they happen.

    `heard` gets the person's utterance as SignOff builds it, growing piece by
    piece; it is written once it stops growing, with whoever the voice tap
    says said it. `said` gets each reply of Iris's, whole. `end` is the wake
    gate closing.
    """

    def __init__(
        self,
        station: str,
        identify: Callable[[], Awaitable],
        present: Callable[[], tuple[str, ...]] = lambda: (),
        audio: Callable[[float, float], list] | None = None,
    ) -> None:
        self._station = station
        self._identify = identify
        self._present = present
        # audio(since, until): the voice tap's turns that ended between two
        # monotonic times and no line has taken yet (VoiceTap.claim_turns).
        self._audio = audio
        self._conversation: int | None = None
        self._people: set[str] = set()
        self._sealed: tuple[int, float, set[str]] | None = None
        self._last_line = 0.0
        # (when, text, monotonic time of its first words, and of its last)
        self._utterance: tuple[datetime, str, float, float] | None = None
        self._writes: list[asyncio.Task] = []
        self._lock = asyncio.Lock()

    def heard(self, utterance: str) -> None:
        utterance = utterance.strip()
        if not utterance:
            return
        if self._utterance and utterance.startswith(self._utterance[1]):
            self._utterance = (self._utterance[0], utterance, self._utterance[2], _clock())
            return
        self._flush_heard()
        self._utterance = (_now(), utterance, _clock(), _clock())

    def said(self, text: str) -> None:
        if text := " ".join(text.split()):
            self._flush_heard()
            self._write(_now(), None, text)

    def _flush_heard(self) -> None:
        if self._utterance:
            at, text, first, last = self._utterance
            self._utterance = None
            self._write(at, self._identify, text, (first - AUDIO_BEFORE, last + AUDIO_AFTER))

    def _write(self, at: datetime, identify: Callable[[], Awaitable] | None, text: str,
               window: tuple[float, float] | None = None) -> None:
        self._writes = [t for t in self._writes if not t.done()]
        self._writes.append(asyncio.create_task(self._line(at, identify, text, window)))

    async def _line(self, at: datetime, identify: Callable[[], Awaitable] | None, text: str,
                    window: tuple[float, float] | None = None) -> None:
        who = IRIS
        turns: list = []
        if identify:
            try:
                speaker = await identify()
                who = speaker.label or SOMEONE
            except Exception as err:  # noqa: BLE001
                logger.debug(f"conversations: could not tell who said a line: {err}")
                who = SOMEONE
            if self._audio and window:
                try:
                    turns = self._audio(*window)
                except Exception as err:  # noqa: BLE001
                    logger.debug(f"conversations: no audio for a line: {err}")
        async with self._lock:
            try:
                now = _clock()
                if self._conversation is not None and now - self._last_line > CONVERSATION_GAP:
                    await self._seal()
                    self._sealed = None
                if self._conversation is None and self._sealed and now - self._sealed[1] <= REOPEN_WITHIN:
                    self._conversation, _, self._people = self._sealed
                    self._sealed = None
                if self._conversation is None:
                    self._conversation = await asyncio.to_thread(_open, self._station, at)
                    self._people = set()
                self._last_line = now
                if who not in (IRIS, SOMEONE):
                    self._people.add(who)
                await asyncio.to_thread(_add, self._conversation, at, who, text, turns)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"conversations: could not keep a line: {err}")

    async def _seal(self) -> None:
        conversation, self._conversation = self._conversation, None
        if conversation is None:
            return
        people = self._people
        if not people:
            # Only Iris spoke (a greeting, an announcement): it was said to
            # whoever the camera knew to be there.
            people = set(self._present())
        try:
            kept = await asyncio.to_thread(_close, conversation, _now(), people)
            self._sealed = (conversation, _clock(), set(people)) if kept else None
            logger.info(
                "conversations: dropped one with nobody recognised in it" if not kept
                else f"conversations: kept one with {', '.join(spoken_names(tuple(sorted(people))))}"
                if people else "conversations: kept one with nobody recognised, for the voice review"
            )
        except Exception as err:  # noqa: BLE001
            logger.warning(f"conversations: could not close one: {err}")

    async def end(self) -> None:
        self._flush_heard()
        if self._writes:
            await asyncio.gather(*self._writes, return_exceptions=True)
            self._writes = []
        async with self._lock:
            await self._seal()


# -- picking up where the last conversation left off -------------------------

RECALL = Path(os.environ.get("KITCHEN_RECALL", config.data("recall.json")))
RECALL_HOURS = float(os.environ.get("KITCHEN_RECALL_HOURS", "6"))
RECALL_CONVERSATIONS = 3
RECALL_CHARS = 2500
_RECALL_LOCK = threading.Lock()


def _recall_load() -> dict[str, list[dict]]:
    try:
        return json.loads(RECALL.read_text())
    except (OSError, ValueError):
        return {}


def _recall_save(kept: dict[str, list[dict]]) -> None:
    fresh = not RECALL.exists()
    RECALL.write_text(json.dumps(kept, ensure_ascii=False))
    if fresh:
        RECALL.chmod(0o600)


def _recall_add(station: str, at: datetime, who: str, text: str, new: bool) -> None:
    with _RECALL_LOCK:
        _recall_append(station, at, who, text, new)


def _recall_append(station: str, at: datetime, who: str, text: str, new: bool) -> None:
    kept = _recall_load()
    since = _stamp(at - timedelta(hours=RECALL_HOURS))
    talks = [c for c in kept.get(station, []) if c["lines"] and c["lines"][-1]["at"] >= since]
    if new or not talks:
        talks.append({"lines": []})
    talks[-1]["lines"].append({"at": _stamp(at), "who": who, "text": text})
    kept[station] = talks[-(RECALL_CONVERSATIONS + 2):]
    _recall_save(kept)


def recall_text(station: str, present: tuple[str, ...]) -> str:
    """The last few conversations at `station` that everyone `present` took
    part in, as a transcript; empty when there are none."""
    if not present:
        return ""
    since = _stamp(_now() - timedelta(hours=RECALL_HOURS))
    chosen = []
    for talk in _recall_load().get(station, []):
        lines = sorted(talk["lines"], key=lambda line: line["at"])
        if not lines or lines[-1]["at"] < since:
            continue
        people = {line["who"] for line in lines} - {IRIS, SOMEONE}
        if people and set(present) <= people:
            chosen.append(lines)
    out = []
    for lines in chosen[-RECALL_CONVERSATIONS:]:
        ago = int((_now() - datetime.fromisoformat(lines[-1]["at"])).total_seconds() // 60)
        out.append(f"--- {lines[0]['at'][11:16]}, ended {ago} min ago")
        for line in lines:
            who = IRIS if line["who"] == IRIS else "someone unrecognised" if line["who"] == SOMEONE \
                else spoken_names((line["who"],))[0]
            text = line["text"]
            if line["who"] == IRIS and len(text) > IRIS_CHARS:
                text = text[:IRIS_CHARS].rsplit(" ", 1)[0] + " […]"
            out.append(f"[{line['at'][11:16]} {who}] {text}")
    return "\n".join(out)[-RECALL_CHARS:]


class Recall:
    """Every station's last few conversations, both sides, so the next one can
    pick up from them (the `recall_earlier` tool): even where nothing is kept
    for reports (the bedroom), for RECALL_HOURS only, and outside the reports
    altogether. A file rather than memory, so a restart in the middle of an
    errand does not lose it (2026-10-30 23:27).

    A tool rather than a note at the wake: Gemini Live used the note in 2 of
    16 tries at "as I was saying before, you agreed", and the tool in 7 of 7.
    Told in the system prompt that such notes were its memory, it began
    inventing earlier conversations instead.

    Fed like `Recorder`: `heard` with the growing utterance, `said` with each
    reply, `end` when the wake gate closes. Farewells (`skip`) are left out:
    a goodbye in what the model is handed reads as the conversation ending.
    """

    def __init__(
        self,
        station: str,
        identify: Callable[[], Awaitable],
        skip: Callable[[str], bool] = lambda _text: False,
    ) -> None:
        self._station = station
        self._identify = identify
        self._skip = skip
        self._started = False
        self._utterance: tuple[datetime, str] | None = None
        self._writes: list[asyncio.Task] = []
        self._lock = asyncio.Lock()

    def heard(self, utterance: str) -> None:
        utterance = utterance.strip()
        if not utterance:
            return
        if self._utterance and utterance.startswith(self._utterance[1]):
            self._utterance = (self._utterance[0], utterance)
            return
        self._flush_heard()
        self._utterance = (_now(), utterance)

    def said(self, text: str) -> None:
        if text := " ".join(text.split()):
            self._flush_heard()
            self._write(_now(), None, text)

    def _flush_heard(self) -> None:
        if self._utterance:
            at, text = self._utterance
            self._utterance = None
            self._write(at, self._identify, text)

    def _write(self, at: datetime, identify: Callable[[], Awaitable] | None, text: str) -> None:
        if self._skip(text):
            return
        self._writes = [t for t in self._writes if not t.done()]
        self._writes.append(asyncio.create_task(self._line(at, identify, text)))

    async def _line(self, at: datetime, identify: Callable[[], Awaitable] | None, text: str) -> None:
        who = IRIS
        if identify:
            try:
                who = (await identify()).label or SOMEONE
            except Exception:  # noqa: BLE001
                who = SOMEONE
        async with self._lock:
            try:
                await asyncio.to_thread(_recall_add, self._station, at, who, text, not self._started)
                self._started = True
            except Exception as err:  # noqa: BLE001
                logger.warning(f"recall: could not keep a line: {err}")

    async def end(self) -> None:
        self._flush_heard()
        if self._writes:
            await asyncio.gather(*self._writes, return_exceptions=True)
            self._writes = []
        self._started = False


# -- reading ------------------------------------------------------------------


def _lines_between(person: str, start: datetime, until: datetime) -> list[dict]:
    """Every line of every conversation `person` took part in, in order."""
    with closing(_connect()) as db:
        rows = db.execute(
            """SELECT c.id, c.station, c.people, l.at, l.who, l.text
                 FROM conversations c JOIN lines l ON l.conversation = c.id
                WHERE c.started >= ? AND c.started < ? AND c.ended IS NOT NULL
                  AND (',' || c.people || ',') LIKE ?
                ORDER BY l.at, l.id""",
            (_stamp(start), _stamp(until), f"%,{person},%"),
        ).fetchall()
    return [dict(r) for r in rows]


def _transcript(lines: list[dict], person: str) -> str:
    """Lines as `[08:10 Nonno] ...`, one conversation after another."""
    out: list[str] = []
    current = None
    for line in lines:
        if line["id"] != current:
            current = line["id"]
            others = [p for p in line["people"].split(",") if p and p != person]
            out.append(
                f"--- conversation at {line['at'][11:16]}"
                + (f", with {', '.join(spoken_names(tuple(others)))} also there" if others else "")
            )
        who = IRIS if line["who"] == IRIS else "someone unrecognised" if line["who"] == SOMEONE \
            else spoken_names((line["who"],))[0]
        text = line["text"]
        if line["who"] == IRIS and len(text) > IRIS_CHARS:
            text = text[:IRIS_CHARS].rsplit(" ", 1)[0] + " […]"
        out.append(f"[{line['at'][11:16]} {who}] {text}")
    text = "\n".join(out)
    return text[-PROMPT_CHARS:]


def _summaries(person: str, kind: str, start: date, until: date) -> list[dict]:
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT * FROM summaries WHERE person = ? AND kind = ? AND start < ? AND until > ? ORDER BY start",
            (person, kind, until.isoformat(), start.isoformat()),
        ).fetchall()
    return [dict(r) for r in rows]


def _store_summary(person: str, kind: str, start: date, until: date, text: str, count: int) -> None:
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT OR REPLACE INTO summaries (person, kind, start, until, text, conversations, made)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (person, kind, start.isoformat(), until.isoformat(), text, count, _stamp(_now())),
        )


# -- the model ----------------------------------------------------------------


def _chat(prompt: str, timeout: float = 90, model: str | None = None) -> str:
    """One text answer from the same provider as the voice."""
    payload = {"model": model or MODEL, "messages": [{"role": "user", "content": prompt}]}
    if PROVIDER == "gemini":
        url, key = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GOOGLE_API_KEY"
    else:
        url, key = "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {secret(key)}", "Content-Type": "application/json"},
    )
    body = json.loads(urllib.request.urlopen(request, timeout=timeout).read())
    return body["choices"][0]["message"]["content"].strip()


def _about(person: str) -> str:
    name = spoken_names((person,))[0]
    return (
        f"{name} is a member of the household. {roles.OWNER}, who runs the house, reads this "
        f"to look after {name} and to notice changes over time."
    )


DAY_PROMPT = (
    "{about} Below is every conversation {name} had on {day} with Iris, the voice "
    "assistant on the kitchen display. Iris's long replies are cut short with […].\n\n"
    "Write the day's summary in English, at most 180 words, plain text, no headings. "
    "Cover: when and how much {name} talked; the topics and what they asked for; "
    "mood, energy and manner (cheerful, short, confused, repeating themselves); "
    "anything about health, pain, sleep, food, medication or falls; worries, plans "
    "and people mentioned; and anything unusual. Quote a few telling words in the "
    "original language. Only what the conversations show: no guesses, no advice.\n\n"
    "{transcript}"
)

WEEK_PROMPT = (
    "{about} Below are the daily summaries of {name}'s conversations with Iris, the "
    "kitchen voice assistant, for the week of {start} to {until}.\n\n"
    "Fold them into one summary of the week in English, at most 200 words, plain "
    "text: how much they talked and when, the main topics, mood and how it moved "
    "through the week, health and wellbeing mentions, worries and people, and "
    "anything that changed or stood out. Keep dates for anything notable. Only "
    "what the summaries say.\n\n{summaries}"
)

REPORT_PROMPT = (
    "{about} {owner} asks about {name}: \"{question}\"\n\n"
    "Here is what the house has for {start} to {until}: {name}'s conversations with "
    "Iris, the kitchen voice assistant (word for word for recent days, summaries for "
    "older ones), and the diary of what {name} did each day (medication, meals and "
    "the like, as recorded).\n\n"
    "Answer {owner} with an analysis, in English, at most 220 words, written to be "
    "read aloud: no lists, no headings. Lead with the answer to what {owner_he} asked. Then "
    "what stands out: mood and how it changed, health or wellbeing mentions, "
    "worries, how much and when {name} talked, the diary, and anything {owner} "
    "may want to follow up. Say plainly where the material is thin. Only what the "
    "material shows.\n\n{material}"
)


# -- upkeep -------------------------------------------------------------------


def _people_on(day: date) -> dict[str, int]:
    """Who took part in conversations started on `day`, with how many."""
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT people FROM conversations WHERE ended IS NOT NULL AND started >= ? AND started < ?",
            (day.isoformat(), (day + timedelta(days=1)).isoformat()),
        ).fetchall()
    counts: dict[str, int] = {}
    for row in rows:
        for person in filter(None, row["people"].split(",")):
            counts[person] = counts.get(person, 0) + 1
    return counts


def _finished_days(today: date) -> list[date]:
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT DISTINCT substr(started, 1, 10) AS day FROM conversations"
            " WHERE ended IS NOT NULL AND started < ?",
            (today.isoformat(),),
        ).fetchall()
    return sorted(date.fromisoformat(r["day"]) for r in rows)


def _has_summary(person: str, kind: str, start: date) -> bool:
    with closing(_connect()) as db:
        return db.execute(
            "SELECT 1 FROM summaries WHERE person = ? AND kind = ? AND start = ?",
            (person, kind, start.isoformat()),
        ).fetchone() is not None


def summarise_day(person: str, day: date, count: int, chat: Callable[[str], str] = None) -> str:
    chat = chat or _chat
    start = datetime.combine(day, datetime.min.time())
    lines = _lines_between(person, start, start + timedelta(days=1))
    name = spoken_names((person,))[0]
    text = chat(DAY_PROMPT.format(
        about=_about(person), name=name, day=f"{day:%A %d %B %Y}", transcript=_transcript(lines, person)
    ))
    _store_summary(person, "day", day, day + timedelta(days=1), text, count)
    return text


def _drop_text_before(cutoff: date) -> int:
    """Delete the full text of finished days before `cutoff` whose people all
    have that day's summary. Returns how many conversations went."""
    with closing(_connect()) as db, db:
        rows = db.execute(
            "SELECT id, substr(started, 1, 10) AS day, people FROM conversations WHERE started < ?",
            (cutoff.isoformat(),),
        ).fetchall()
        gone = 0
        for row in rows:
            people = [p for p in row["people"].split(",") if p]
            if all(
                db.execute(
                    "SELECT 1 FROM summaries WHERE person = ? AND kind = 'day' AND start = ?", (p, row["day"])
                ).fetchone()
                for p in people
            ):
                db.execute("DELETE FROM conversations WHERE id = ?", (row["id"],))
                gone += 1
        return gone


def _drop_audio_before(cutoff: datetime) -> int:
    """Delete the audio of lines heard before `cutoff`; the text stays."""
    with closing(_connect()) as db, db:
        return db.execute(
            "DELETE FROM audio WHERE line IN (SELECT id FROM lines WHERE at < ?)", (_stamp(cutoff),)
        ).rowcount


def _fold_weeks(cutoff: date, chat: Callable[[str], str]) -> int:
    """Fold day summaries from whole weeks before `cutoff` into week summaries."""
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT DISTINCT person, start FROM summaries WHERE kind = 'day' AND start < ?",
            (cutoff.isoformat(),),
        ).fetchall()
    weeks = {(r["person"], (d := date.fromisoformat(r["start"])) - timedelta(days=d.weekday())) for r in rows}
    folded = 0
    for person, monday in sorted(weeks):
        sunday_after = monday + timedelta(days=7)
        if sunday_after > cutoff:
            continue
        days = _summaries(person, "day", monday, sunday_after)
        if not days:
            continue
        name = spoken_names((person,))[0]
        text = chat(WEEK_PROMPT.format(
            about=_about(person), name=name, start=f"{monday:%d %B %Y}",
            until=f"{sunday_after - timedelta(days=1):%d %B %Y}",
            summaries="\n\n".join(f"{date.fromisoformat(d['start']):%A %d %B}: {d['text']}" for d in days),
        ))
        _store_summary(person, "week", monday, sunday_after, text, sum(d["conversations"] for d in days))
        with closing(_connect()) as db, db:
            db.execute(
                "DELETE FROM summaries WHERE person = ? AND kind = 'day' AND start >= ? AND start < ?",
                (person, monday.isoformat(), sunday_after.isoformat()),
            )
        folded += 1
    return folded


def upkeep(today: date | None = None, chat: Callable[[str], str] | None = None) -> dict:
    """Summarise finished days, then let go of what the summaries now cover."""
    chat = chat or _chat
    today = today or _now().date()
    made = 0
    for day in _finished_days(today):
        for person, count in _people_on(day).items():
            if not _has_summary(person, "day", day):
                summarise_day(person, day, count, chat)
                made += 1
    dropped = _drop_text_before(today - timedelta(days=FULL_DAYS))
    unheard = _drop_audio_before(_now() - timedelta(days=AUDIO_DAYS))
    folded = _fold_weeks(today - timedelta(days=DAY_SUMMARY_DAYS), chat)
    if made or dropped or folded or unheard:
        logger.info(
            f"conversations: {made} day summaries made, {dropped} conversations past "
            f"{FULL_DAYS} days let go, {unheard} lines' audio past {AUDIO_DAYS} days deleted, "
            f"{folded} weeks folded"
        )
    return {"day_summaries": made, "conversations_dropped": dropped, "weeks_folded": folded,
            "audio_dropped": unheard}


_upkeep: asyncio.Task | None = None


async def _keep_up() -> None:
    while True:
        try:
            await asyncio.to_thread(upkeep)
        except Exception as err:  # noqa: BLE001
            logger.warning(f"conversations: upkeep failed, trying again later: {err}")
        await asyncio.sleep(UPKEEP_EVERY)


def start_upkeep() -> None:
    """Once per process, from inside the event loop."""
    global _upkeep
    if _upkeep is None or _upkeep.done():
        _upkeep = asyncio.get_running_loop().create_task(_keep_up())


# -- reports ------------------------------------------------------------------


def material(person: str, days: int, today: date | None = None) -> str:
    """Everything kept about `person` over the last `days` days: the words
    themselves while they are kept, the summaries after."""
    today = today or _now().date()
    start = today - timedelta(days=days - 1)
    until = today + timedelta(days=1)
    parts = [
        f"Week of {date.fromisoformat(w['start']):%d %B %Y} (summary): {w['text']}"
        for w in _summaries(person, "week", start, until)
    ]
    summaries = {d["start"]: d for d in _summaries(person, "day", start, until)}
    day = start
    while day < until:
        begin = datetime.combine(day, datetime.min.time())
        if lines := _lines_between(person, begin, begin + timedelta(days=1)):
            parts.append(f"{day:%A %d %B} (word for word):\n{_transcript(lines, person)}")
        elif summary := summaries.get(day.isoformat()):
            parts.append(f"{day:%A %d %B} (summary): {summary['text']}")
        day += timedelta(days=1)
    return "\n\n".join(parts)


async def report(person: str, question: str, days: int = 7, chat: Callable[[str], str] | None = None) -> dict:
    days = max(1, min(int(days or 7), 3660))
    found = await asyncio.to_thread(material, person, days)
    name = spoken_names((person,))[0]
    if not found:
        return {"report": f"I have no conversations with {name} kept from the last {days} days."}
    today = _now().date()
    start = today - timedelta(days=days - 1)
    diary = await habits.history(person, days=days, limit=300)
    diary_text = "; ".join(f"{e['at'][:16]} {e['what']}" + (f" ({e['note']})" if e.get("note") else "")
                           for e in reversed(diary)) or "nothing recorded"
    prompt = REPORT_PROMPT.format(
        owner=roles.OWNER,
        owner_he=roles.OWNER_HE,
        about=_about(person), name=name, question=question or "How has he been?",
        start=f"{start:%d %B %Y}", until=f"{today:%d %B %Y}",
        material=f"{found}\n\nDiary: {diary_text}",
    )
    text = await asyncio.to_thread(chat or _chat, prompt)
    return {"report": text, "about": name, "days": days}
