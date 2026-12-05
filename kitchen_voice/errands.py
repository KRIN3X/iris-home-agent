#!/usr/bin/env python3
"""Something you want said to someone in the kitchen, said when they are there.

The need is small and specific: from WhatsApp, away from the house, ask the
kitchen assistant to tell Nonno something — and have it told *as the assistant*,
not read out as a dictated message.

Four choices shape all of this.

**A queue, not an endpoint.** The obvious build is "make the kitchen say this
now". But the whole reason to send a message to your father is that you cannot
tell him yourself, which almost always means he is not standing at the display
when you press send. Speaking immediately would talk to an empty room and the
errand would be gone. So an errand is stored, and delivery waits for him.

**It is an instruction, not a script.** The text you send is handed to the
model as the point to get across, the same way timers and medication nudges
are. The model chooses the words, in his language, in its own register. That
is the entire difference between a house assistant and an answering machine.

**Strictly the right person, and you are told when that fails.** Delivery
needs the recipient recognised in the room. Face recognition here is
best-effort — it confuses similar faces and often misses someone standing at
the display — so insisting on a match means some errands are never delivered.
That is the correct trade: saying a private thing to the wrong person cannot
be undone, and a missed errand can be, as long as nobody is left believing a
message landed when it did not. Hence the expiry, and hence the report.

**Proof is a picture, not a log line.** "Delivered" only means audio was
played into a room. Whether he was there for it, heard it, reacted to it, is
not something this process can know. So the Tapo frame is captured every few
seconds for a minute from the moment it speaks, and contact-sheeted into one
image. It is the only honest answer to "did he actually get it?".

**Where, when it is asked for.** By default an errand waits for the camera,
so it is said in the kitchen. Sent `--at` another station (`stations.yaml`)
it is said there instead, through that device, as soon as nobody is talking
to it: those stations have no camera to wait for, so the instruction to say
it there is the only signal there is. The first WhatsApp test that named a
room — "ask someone in the bedroom…" — had no way to say so, and Hermes
improvised with Home Assistant's text-to-speech: a stranger's voice, in
English, out of the kitchen display.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from loguru import logger

import config
import people
import roles
import stations
from stations import Station

DB = Path(os.environ.get("KITCHEN_ERRANDS", config.data("errands.db")))

# How often to look for a deliverable errand. Faster than the medication
# sweep: an errand is usually sent because it is wanted now, and he may be in
# the kitchen for ninety seconds.
WATCH_SECONDS = float(os.environ.get("KITCHEN_ERRANDS_WATCH", "6"))

# How long an undelivered errand stays live before it is given up on and
# reported back. A morning instruction is worthless by the evening, and
# delivering it then is worse than not delivering it.
DEFAULT_HOURS = float(os.environ.get("KITCHEN_ERRANDS_HOURS", "8"))

# The reaction clip. Frigate records this camera continuously and will cut an
# MP4 for an arbitrary past window, so the minute after the assistant speaks
# can simply be asked for afterwards — no camera credentials, no Home
# Assistant round-trip, no token, and no second subscriber on the stream.
CAMERA = os.environ.get(
    "KITCHEN_ERRAND_CAMERA",
    config.service("frigate") + "/api/" + config.camera("kitchen") + "/start/{start}/end/{end}/clip.mp4",
)

# Who the camera is capable of putting a name to. Checked before an errand is
# accepted, because the alternative is an errand that is taken in good faith,
# waits all day for a face that was never enrolled, and expires.
FACES = os.environ.get("KITCHEN_FACES", config.service("frigate") + "/api/faces")
PROOF = Path(os.environ.get("KITCHEN_ERRAND_PROOF", config.data("errand-proof")))
PROOF_SECONDS = float(os.environ.get("KITCHEN_ERRAND_PROOF_SECONDS", "60"))

# A couple of seconds before it spoke, so the clip opens on the room as it was
# rather than mid-sentence. Only possible because this is retrospective.
PROOF_LEAD = float(os.environ.get("KITCHEN_ERRAND_PROOF_LEAD", "3"))

# Frigate writes recordings in segments, so the tail of the window is not on
# disk the instant it happens. Measured: a clip ending 5 s ago already returns
# 200, but slightly short. This is the margin before asking.
PROOF_SETTLE = float(os.environ.get("KITCHEN_ERRAND_PROOF_SETTLE", "12"))

# Stop trying after this long. Bounds the retry without needing an attempts
# column: past this the recording may be gone and the moment is no longer
# worth watching anyway.
PROOF_GIVE_UP = float(os.environ.get("KITCHEN_ERRAND_PROOF_GIVEUP", "1800"))

# Frigate's clip carries the camera's microphone, so the recording has sound:
# the assistant speaking, and whatever was said back.
#
# Kept, and that was the household's call rather than a default nobody chose.
# It is worth being clear about what it costs, because this is the one thing
# in the whole system that puts kitchen audio on disk and then sends it out
# through somebody else's servers. It was kept because "did he actually say
# he'd take it" is the question the clip exists to answer, and a silent video
# of a man nodding does not answer it.
#
# Set KITCHEN_ERRAND_CLIP_AUDIO=0 to strip it. That path is a remux, not a
# re-encode, so it costs no real CPU — the choice here is about privacy, not
# performance.
CLIP_AUDIO = os.environ.get("KITCHEN_ERRAND_CLIP_AUDIO", "1") == "1"

# These are camera stills of a man in his own kitchen. They exist to answer
# one question once, and then they are nobody's business.
PROOF_KEEP_DAYS = float(os.environ.get("KITCHEN_ERRAND_PROOF_KEEP", "7"))

# How long the microphone stays open after an errand is delivered, so it can
# be answered without saying the wake word first.
#
# This is only the wait for them to *start* replying. Once anybody speaks, the
# gate's own clock restarts on every utterance from either side, so the
# conversation then runs exactly as long as it needs to and ends on silence or
# a sign-off. Matching the wake-word window makes a delivered errand
# indistinguishable from a conversation the person started themselves.
#
# The usual argument against opening the microphone unprompted is that a
# kitchen has a radio on and the agent ends up answering it. That argument is
# weaker here than for a timer: an errand is only ever spoken when the camera
# has put a name to someone standing in the room, so there is a person there
# to reply.
LISTEN_AFTER = float(os.environ.get("KITCHEN_ERRAND_LISTEN", "25"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS errands (
    id         INTEGER PRIMARY KEY,
    recipient  TEXT NOT NULL,
    message    TEXT NOT NULL,
    sender     TEXT NOT NULL DEFAULT '',
    queued_at  TEXT NOT NULL,
    not_before TEXT NOT NULL DEFAULT '',
    expires_at TEXT NOT NULL,
    state      TEXT NOT NULL DEFAULT 'waiting',
    settled_at TEXT,
    proof      TEXT NOT NULL DEFAULT '',
    reported   INTEGER NOT NULL DEFAULT 0,
    kind       TEXT NOT NULL DEFAULT 'tell',
    reply      TEXT NOT NULL DEFAULT '',
    reply_sent INTEGER NOT NULL DEFAULT 0,
    station    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS errands_pending ON errands(state, expires_at);
CREATE INDEX IF NOT EXISTS errands_unreported ON errands(reported, state);
"""


def _connect() -> sqlite3.Connection:
    fresh = not DB.exists()
    # SQLite will not create a missing parent, and its complaint — "unable to
    # open database file" — says nothing about which file or why.
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=5)
    db.row_factory = sqlite3.Row
    db.executescript(_SCHEMA)
    # `not_before` arrived after the table did. CREATE TABLE IF NOT EXISTS
    # will not add it to a database built before it, and the first errand
    # would then fail on an unknown column rather than on anything useful.
    columns = {row["name"] for row in db.execute("PRAGMA table_info(errands)")}
    added = {
        "not_before": "TEXT NOT NULL DEFAULT ''",
        "kind": "TEXT NOT NULL DEFAULT 'tell'",
        "reply": "TEXT NOT NULL DEFAULT ''",
        "reply_sent": "INTEGER NOT NULL DEFAULT 0",
        "station": "TEXT NOT NULL DEFAULT ''",
    }
    for column, spec in added.items():
        if column not in columns:
            db.execute(f"ALTER TABLE errands ADD COLUMN {column} {spec}")
    db.commit()
    if fresh:
        # Owner-only, for the same reason as the habit log: this file holds
        # what one person was told, in a directory several services can read.
        DB.chmod(0o600)
    return db


def _clock(at: datetime | None = None) -> str:
    return (at or datetime.now()).isoformat(timespec="seconds")


_RELATIVE = re.compile(
    r"^(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes"
    r"|h|hr|hrs|hour|hours|d|day|days)$"
)
_CLOCK = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$")
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def when_from(text: str, now: datetime | None = None) -> datetime | None:
    """Read "in 5 minutes", "at 8am", "tomorrow 07:30" or an ISO timestamp.

    None means "as soon as they are seen", which is the ordinary case.

    Hermes writes these, not a person, so this has to cope with the several
    shapes a model will produce for one intent — and refuse clearly rather
    than guess at anything else. A misread delay is an errand that arrives at
    the wrong hour, and for a medication reminder that is worse than one that
    does not arrive at all.
    """
    now = now or datetime.now()
    text = (text or "").strip().lower()
    if not text or text in ("now", "asap", "immediately", "subito"):
        return None

    # A day word shifts the result forward; the rest of the string still has
    # to parse on its own.
    tomorrow = False
    for word in ("tomorrow", "domani"):
        if word in text:
            tomorrow = True
            text = text.replace(word, " ")
    text = re.sub(r"\b(at|in|after|alle|tra)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if match := _RELATIVE.match(text):
        if tomorrow:
            raise ValueError("a delay and 'tomorrow' together are ambiguous")
        amount, unit = float(match.group(1)), match.group(2)[0]
        return now + timedelta(seconds=amount * _UNITS[unit])

    if match := _CLOCK.match(text):
        hour, minute, half = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        if half == "pm" and hour < 12:
            hour += 12
        elif half == "am" and hour == 12:
            hour = 0
        if hour > 23 or minute > 59:
            raise ValueError(f"there is no such time as '{text}'")
        at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        # An hour already gone past today means the next one, which is what
        # anybody saying "at 7" late in the evening means.
        if tomorrow or at <= now:
            at += timedelta(days=1)
        return at

    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"cannot read '{text}' as a time; try '20m', '2h', '8am' or 'tomorrow 07:30'"
        ) from None
    return at + timedelta(days=1) if tomorrow else at


def spoken_time(stamp: str | None) -> str:
    """An ISO timestamp as something worth reading in a WhatsApp message."""
    if not stamp:
        return "?"
    try:
        when = datetime.fromisoformat(stamp)
    except ValueError:
        return stamp
    today = datetime.now().date()
    return when.strftime("%H:%M") if when.date() == today else when.strftime("%H:%M on %d %b")


# --------------------------------------------------------------------------
# the store
# --------------------------------------------------------------------------


def recognisable() -> set[str]:
    """The face labels Frigate can actually put a name to.

    Not the same set as `people.yaml`, in both directions: a face can be
    enrolled with no profile written for it, which is deliverable but
    undescribed, and a profile can be written for a face nobody ever
    enrolled, which can never be delivered to at all.

    Falls back to the profiles when Frigate cannot be reached. Refusing every
    errand in the house because a container is restarting is the worse of the
    two failures.
    """
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(FACES, timeout=3) as reply:
            names = set(json.load(reply))
        names.discard("train")  # Frigate's own training bucket, not a person
        return names
    except Exception as err:  # noqa: BLE001
        logger.debug(f"face library unreachable, falling back to people.yaml: {err}")
        return set(people.load())


def addressable() -> list[str]:
    """Every name an errand could be sent to, as a human would write them."""
    profiles = people.load()
    spoken = []
    for label in recognisable():
        person = profiles.get(label)
        spoken.append(person.call_them if person else label)
    return sorted(spoken, key=str.lower) + ["anyone (whoever is in the kitchen)"]


def display(label: str, where: Station | None = None) -> str:
    """A stored recipient, as a person would say it."""
    if label == ANYONE:
        return f"whoever is in {(where or stations.KITCHEN).name}"
    profiles = people.load()
    return profiles[label].call_them if label in profiles else label


def place(errand: dict) -> Station:
    """Where an errand is to be said. No station is the camera's choice,
    which is the kitchen."""
    return stations.station(errand.get("station") or None) or stations.KITCHEN


def _camera_ids() -> tuple[str, ...]:
    """Station values whose errands wait for the camera: none given, or a
    station that has one."""
    return ("", *(s.id for s in stations.all_stations().values() if s.camera))


KINDS = ("tell", "ask", "task")

# "Tell whoever is in the kitchen dinner is ready" has no face to wait for.
ANYONE = "*"
_ANYONE_WORDS = {
    "*", "anyone", "anybody", "someone", "somebody", "whoever", "whoever is there",
    "whoever is in the kitchen", "kitchen", "the kitchen", "everyone", "everybody",
    "qualcuno", "chiunque", "tutti",
}


def queue(
    recipient: str,
    message: str,
    sender: str = "",
    hours: float | None = None,
    after: datetime | None = None,
    kind: str = "tell",
    at: str = "",
) -> dict:
    """Put an errand in the queue. Returns what was stored, for confirmation.

    `after` holds it back until a time. It narrows delivery rather than
    forcing it: the recipient still has to be recognised, so "at 8am" means
    "not before 8am, and then when I see him".

    `kind` is what the assistant is to do when they are there: `tell` them
    something, `ask` them something and send the answer back, or carry out a
    `task` for them with its tools ("put the news on for him").

    `at` is the station to say it at. Empty, or a station with the camera,
    waits for the recipient to be recognised there; any other station says
    it as soon as its device is free.
    """
    message = message.strip()
    if not message:
        return {"error": "There is no message to pass on."}
    if kind not in KINDS:
        return {"error": f"Unknown errand kind '{kind}'; use one of {', '.join(KINDS)}."}
    where = stations.station(at) if at.strip() else None
    if at.strip() and where is None:
        return {
            "error": (
                f"There is no assistant device at '{at}'. It can speak at: "
                + ", ".join(f"{s.id} ({s.name})" for s in stations.all_stations().values())
                + "."
            )
        }
    seen = where is None or where.camera

    # Resolved to Frigate's spelling now rather than at delivery, so "dad",
    # "nonno" and "Nonno" cannot become three separate undeliverable errands.
    if " ".join(recipient.lower().split()) in _ANYONE_WORDS:
        label = ANYONE
    else:
        label = people.label_for(recipient)
    if label != ANYONE and not seen and label not in recognisable() | set(people.load()):
        return {
            "error": (
                f"Nobody called '{recipient}' is known in the house. It can be sent to: "
                f"{', '.join(addressable())}."
            )
        }
    if label != ANYONE and seen and label not in recognisable():
        # Refused rather than stored. An errand nobody can receive is not a
        # pending errand, it is a typo, and the moment to say so is now —
        # while whoever sent it is still listening.
        return {
            "error": (
                f"The kitchen camera cannot recognise anybody called '{recipient}', so "
                f"this could never be delivered. It can be sent to: "
                f"{', '.join(addressable())}."
            )
        }

    now = datetime.now()
    # The window runs from when it becomes deliverable, not from when it was
    # written. Measured from now instead, "tell him at 8am tomorrow" would
    # expire overnight and be reported as undelivered before 8am ever came.
    opens = max(after, now) if after else now
    expires = opens + timedelta(hours=DEFAULT_HOURS if hours is None else max(0.1, hours))
    with closing(_connect()) as db, db:
        cursor = db.execute(
            "INSERT INTO errands "
            "(recipient, message, sender, queued_at, not_before, expires_at, kind, station) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                label,
                message,
                sender.strip(),
                _clock(now),
                _clock(opens) if after else "",
                _clock(expires),
                kind,
                where.id if where else "",
            ),
        )
    profiles = people.load()
    described = label in profiles or label == ANYONE
    name = display(label, where)
    logger.info(f"errand queued for {name} at {(where or stations.KITCHEN).id}: {message!r}")
    return {
        "ok": True,
        "id": cursor.lastrowid,
        "for": name,
        "at": (where or stations.KITCHEN).name,
        "device": (where or stations.KITCHEN).device,
        "waits_for_camera": seen,
        # Recognisable, but with nothing written about them. It will still be
        # delivered; it just will not be delivered in their language or
        # pitched to who they are.
        "described": described,
        "message": message,
        "kind": kind,
        "from": sender.strip(),
        "not_before": opens.strftime("%H:%M on %d %b") if after else "",
        "expires": expires.strftime("%H:%M on %d %b"),
    }


def _blocking_claim(
    labels: tuple[str, ...], someone_there: bool = False, at: tuple[str, ...] | None = None
) -> dict | None:
    """Take the oldest live errand for anybody currently in the room.

    The select and the state change are one transaction. Two sweeps racing
    here would deliver the same errand twice, which is exactly the failure
    this whole design is trying to avoid.

    `someone_there` means the camera sees a person, recognised or not, which
    is all an errand for "whoever is in the kitchen" needs. `at` is the
    station values to take errands from; by default the camera's.
    """
    # A recognised face is somebody there too.
    if someone_there or labels:
        labels = (*labels, ANYONE)
    if not labels:
        return None
    at = at if at is not None else _camera_ids()
    holes = ",".join("?" * len(labels))
    places = ",".join("?" * len(at))
    now = _clock()
    with closing(_connect()) as db, db:
        row = db.execute(
            f"SELECT * FROM errands WHERE state = 'waiting' AND expires_at > ? "
            f"AND not_before <= ? AND recipient IN ({holes}) AND station IN ({places}) "
            "ORDER BY queued_at LIMIT 1",
            (now, now, *labels, *at),
        ).fetchone()
        if not row:
            return None
        db.execute("UPDATE errands SET state = 'delivering' WHERE id = ?", (row["id"],))
        return dict(row)


def _blocking_claim_at(station: str) -> dict | None:
    """Take the oldest live errand sent to a station with no camera, whoever
    it is for: being sent there is the only signal there is."""
    now = _clock()
    with closing(_connect()) as db, db:
        row = db.execute(
            "SELECT * FROM errands WHERE state = 'waiting' AND expires_at > ? "
            "AND not_before <= ? AND station = ? ORDER BY queued_at LIMIT 1",
            (now, now, station),
        ).fetchone()
        if not row:
            return None
        db.execute("UPDATE errands SET state = 'delivering' WHERE id = ?", (row["id"],))
        return dict(row)


def _blocking_settle(errand_id: int, state: str) -> None:
    with closing(_connect()) as db, db:
        db.execute(
            "UPDATE errands SET state = ?, settled_at = ? WHERE id = ?",
            (state, _clock(), errand_id),
        )


def _blocking_release(errand_id: int) -> None:
    """Hand a claimed errand back, because speaking it failed."""
    with closing(_connect()) as db, db:
        db.execute(
            "UPDATE errands SET state = 'waiting' WHERE id = ? AND state = 'delivering'",
            (errand_id,),
        )


def cancel(errand_id: int) -> dict:
    """Withdraw a waiting errand. Not reported back: whoever cancelled it knows."""
    with closing(_connect()) as db, db:
        row = db.execute("SELECT * FROM errands WHERE id = ?", (errand_id,)).fetchone()
        if not row:
            return {"error": f"There is no errand #{errand_id}."}
        if row["state"] != "waiting":
            return {"error": f"Errand #{errand_id} is already {row['state']}."}
        db.execute(
            "UPDATE errands SET state = 'cancelled', settled_at = ?, reported = 1 WHERE id = ?",
            (_clock(), errand_id),
        )
    return {"ok": True, "id": errand_id, "for": display(row["recipient"], place(dict(row)))}


def _blocking_expire() -> int:
    with closing(_connect()) as db, db:
        cursor = db.execute(
            "UPDATE errands SET state = 'expired', settled_at = ? "
            "WHERE state = 'waiting' AND expires_at <= ?",
            (_clock(), _clock()),
        )
        return cursor.rowcount


def _blocking_revive(at: tuple[str, ...] | None = None) -> int:
    """Rescue errands that were mid-delivery when the process died.

    A crash between claiming and speaking would otherwise strand an errand in
    `delivering` for ever — never sent, never expired, never reported. Only
    the starting station's own, so a bedroom session coming up cannot requeue
    an errand the kitchen is in the middle of saying.
    """
    with closing(_connect()) as db, db:
        if at is None:
            return db.execute("UPDATE errands SET state = 'waiting' WHERE state = 'delivering'").rowcount
        cursor = db.execute(
            "UPDATE errands SET state = 'waiting' WHERE state = 'delivering' "
            f"AND station IN ({','.join('?' * len(at))})",
            at,
        )
        return cursor.rowcount


def _blocking_reply(errand_id: int, reply: str) -> dict | None:
    with closing(_connect()) as db, db:
        row = db.execute("SELECT * FROM errands WHERE id = ?", (errand_id,)).fetchone()
        if not row:
            return None
        db.execute("UPDATE errands SET reply = ? WHERE id = ?", (reply, errand_id))
        return dict(row)


def _blocking_reply_sent(errand_id: int) -> None:
    with closing(_connect()) as db, db:
        db.execute("UPDATE errands SET reply_sent = 1 WHERE id = ?", (errand_id,))


async def record_reply(
    errand_id: int, reply: str, answered_by: str | None = None, where: Station | None = None
) -> dict:
    """The answer to an `ask` errand, sent straight back to whoever asked.

    Straight away rather than with the receipt, because the receipt waits a
    minute and a half for the reaction clip and then for the next cron tick,
    and "has dad eaten?" is a question somebody is waiting on.
    """
    import outbox

    reply = " ".join((reply or "").split())
    if not reply:
        return {"error": "What did they say?"}
    errand = await asyncio.to_thread(_blocking_reply, int(errand_id), reply)
    if not errand:
        return {"error": f"There is no errand #{errand_id}."}
    where = where or place(errand)
    who = people.spoken_names((answered_by,))[0] if answered_by else display(errand["recipient"], where)
    sent = await outbox.tell_owner(
        f'{where.label}: {who} answered your question ("{errand["message"]}"): {reply}'
    )
    if sent.get("ok"):
        await asyncio.to_thread(_blocking_reply_sent, int(errand_id))
    logger.info(f"errand {errand_id}: reply {reply!r} -> {sent}")
    return {"ok": True, "passed_on": bool(sent.get("ok"))}


def _blocking_proof(errand_id: int, path: str) -> None:
    with closing(_connect()) as db, db:
        db.execute("UPDATE errands SET proof = ? WHERE id = ?", (path, errand_id))


def take_report(peek: bool = False) -> list[dict]:
    """Settled errands nobody has been told about yet.

    Marks them reported in the same transaction it reads them, so a second
    run cannot send the same receipt twice. `peek` is for looking without
    consuming, which is what a human debugging this wants.

    A just-delivered errand is held back until its clip exists, because the
    clip cannot be cut until the minute it covers has actually happened. The
    receipt is the only notification, so sending it a minute early would mean
    the video is simply never delivered — which is what happened on the first
    run, and only looked fine because the cron tick landed late.
    """
    patience = _clock(datetime.now() - timedelta(seconds=PROOF_SECONDS + PROOF_SETTLE + 20))
    seen = _camera_ids()
    with closing(_connect()) as db, db:
        rows = [
            dict(row)
            for row in db.execute(
                "SELECT * FROM errands WHERE reported = 0 AND state IN ('delivered', 'expired') "
                "AND (state = 'expired' OR proof <> '' OR settled_at <= ? "
                f"OR station NOT IN ({','.join('?' * len(seen))})) "
                "ORDER BY settled_at",
                (patience, *seen),
            ).fetchall()
        ]
        if rows and not peek:
            db.execute(
                "UPDATE errands SET reported = 1 WHERE id IN "
                f"({','.join('?' * len(rows))})",
                tuple(row["id"] for row in rows),
            )
    return rows


def outstanding() -> list[dict]:
    with closing(_connect()) as db:
        return [
            dict(row)
            for row in db.execute(
                "SELECT * FROM errands WHERE state IN ('waiting', 'delivering') "
                "ORDER BY queued_at"
            ).fetchall()
        ]


def recent(limit: int = 10) -> list[dict]:
    with closing(_connect()) as db:
        return [
            dict(row)
            for row in db.execute(
                "SELECT * FROM errands ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        ]


# How far back a wake is told what has already been passed on. The model keeps
# the earlier conversation in its history, and on 2026-11-15 a wake five
# minutes after Alex's reminder was given opened with the same reminder
# word for word, the boundary note notwithstanding.
DONE_HOURS = float(os.environ.get("KITCHEN_ERRANDS_DONE_HOURS", "3"))


def delivered_note(labels: tuple[str, ...], station: Station, now: datetime | None = None) -> str | None:
    """Errands already given to these people, or at this station, lately."""
    now = now or datetime.now()
    since = (now - timedelta(hours=DONE_HOURS)).isoformat(timespec="seconds")
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT * FROM errands WHERE state = 'delivered' AND settled_at >= ? ORDER BY settled_at",
            (since,),
        ).fetchall()
    parts = []
    for row in map(dict, rows):
        here = row["recipient"] in labels or (row["station"] or stations.KITCHEN.id) == station.id
        if not here:
            continue
        name = display(row["recipient"], station)
        own = row["recipient"] != ANYONE and people.label_for(row["sender"] or "") == row["recipient"]
        what = (
            f"the reminder {name} asked you for" if own
            else f"{row['sender']}'s question for {name}" if row["kind"] == "ask"
            else f"something {row['sender']} asked you to do for {name}" if row["kind"] == "task"
            else f"{row['sender']}'s message for {name}" if row["sender"] else f"a point for {name}"
        )
        parts.append(f"at {spoken_time(row['settled_at'])}, {what}: \"{row['message']}\"")
    if not parts:
        return None
    return (
        "[already done] Earlier you already passed these on, and they are finished: "
        + "; ".join(parts)
        + ". Do not bring any of them up again, or greet anyone with them, unless somebody asks."
    )


def _blocking_awaiting_clip() -> list[dict]:
    """Delivered errands whose minute has elapsed but have no clip yet. Only
    those said where the camera is: anywhere else it recorded nothing."""
    now = datetime.now()
    ready = _clock(now - timedelta(seconds=PROOF_SECONDS + PROOF_SETTLE))
    floor = _clock(now - timedelta(seconds=PROOF_GIVE_UP))
    seen = _camera_ids()
    with closing(_connect()) as db:
        return [
            dict(row)
            for row in db.execute(
                "SELECT id, settled_at FROM errands WHERE state = 'delivered' AND proof = '' "
                f"AND settled_at <= ? AND settled_at > ? AND station IN ({','.join('?' * len(seen))}) "
                "ORDER BY settled_at",
                (ready, floor, *seen),
            ).fetchall()
        ]


def expire_now() -> int:
    """Give up on anything past its window. Safe to call from anywhere.

    The CLI calls this too, deliberately: expiry has to keep working while the
    voice agent is down, or an errand sent to a dead kitchen would sit in
    `waiting` indefinitely and never be reported back.
    """
    return _blocking_expire()


# --------------------------------------------------------------------------
# the reaction shot
# --------------------------------------------------------------------------


def clip_url(spoke_at: datetime) -> str:
    """Frigate's recording for the moment of delivery, as one MP4."""
    start = int(spoke_at.timestamp() - PROOF_LEAD)
    end = int(spoke_at.timestamp() + PROOF_SECONDS)
    return CAMERA.format(start=start, end=end)


def _prune() -> None:
    """Drop proof sheets older than the keep window."""
    if not PROOF.exists():
        return
    cutoff = time.time() - PROOF_KEEP_DAYS * 86400
    for old in PROOF.iterdir():
        try:
            if old.stat().st_mtime < cutoff:
                shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink()
        except OSError as err:
            logger.debug(f"could not prune {old}: {err}")


async def _mute(clip: Path) -> None:
    """Drop the audio track, in place. A remux, so the video is untouched."""
    quiet = clip.with_suffix(".muted.mp4")
    try:
        ffmpeg = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(clip),
            "-c", "copy", "-an", str(quiet),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        _, complaint = await ffmpeg.communicate()
        if ffmpeg.returncode == 0 and quiet.exists() and quiet.stat().st_size:
            quiet.replace(clip)
            clip.chmod(0o600)
            return
        logger.warning(f"could not strip audio from {clip.name}: {complaint.decode()[:200]}")
    except Exception as err:  # noqa: BLE001
        logger.warning(f"could not strip audio from {clip.name}: {err}")
    # Leaving a clip with sound on disk is the thing this exists to avoid, so
    # if the strip failed the clip goes rather than the intent.
    quiet.unlink(missing_ok=True)
    clip.unlink(missing_ok=True)
    raise RuntimeError("clip discarded: its audio could not be removed")


async def capture_proof(errand_id: int, spoke_at: datetime) -> bool:
    """Save Frigate's recording of the minute after delivery as one clip.

    Retrospective on purpose. The first version of this grabbed a still every
    five seconds and contact-sheeted them, which answered "was he in the room"
    but not "how did he take it" — and thirteen stills side by side is not
    what anybody means by watching the moment. Frigate already records this
    camera continuously, so the minute can just be asked for afterwards. No
    stitching, no second subscriber on the stream, and it can begin a few
    seconds *before* the assistant spoke, which live capture cannot do at all.
    """
    import aiohttp

    url = clip_url(spoke_at)
    into = PROOF / f"{errand_id}" / "reaction.mp4"
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(url, timeout=aiohttp.ClientTimeout(total=120)) as reply:
                if reply.status != 200:
                    logger.warning(
                        f"errand {errand_id}: no clip yet ({reply.status}) from {url}"
                    )
                    return False
                video = await reply.read()
    except Exception as err:  # noqa: BLE001
        logger.warning(f"errand {errand_id}: could not fetch the reaction clip: {err}")
        return False

    if not video:
        logger.warning(f"errand {errand_id}: the clip came back empty")
        return False

    PROOF.mkdir(parents=True, exist_ok=True)
    PROOF.chmod(0o700)
    into.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(into.write_bytes, video)
    if not CLIP_AUDIO:
        try:
            await _mute(into)
        except Exception as err:  # noqa: BLE001
            # No proof recorded, so the sweep retries until it gives up. A
            # receipt with no clip is a much smaller problem than a clip of
            # the kitchen's conversation nobody asked to keep.
            logger.warning(f"errand {errand_id}: {err}")
            return False
    # Owner-only, set explicitly rather than inherited. This is video of
    # someone in their own kitchen, and the umask was leaving the first
    # version's stills 664 inside a 700 directory — safe only by accident.
    into.parent.chmod(0o700)
    into.chmod(0o600)
    await asyncio.to_thread(_blocking_proof, errand_id, str(into))
    logger.info(f"errand {errand_id}: {len(video) // 1024} KiB clip -> {into}")
    await asyncio.to_thread(_prune)
    return True


# --------------------------------------------------------------------------
# the delivery
# --------------------------------------------------------------------------


def instruct(
    name: str,
    language: str,
    message: str,
    sender: str,
    kind: str = "tell",
    errand_id: int | None = None,
    where: Station | None = None,
    own: bool = False,
) -> str:
    """Turn a stored errand into something to tell the model to do.

    `own` is a reminder somebody left for themselves.

    Note what this does not contain: the words to say. It contains who is
    there, where it came from, and the point. Everything audible is the
    model's own, which is the whole request — "not in verbatim but on the AI
    voice agent's way".
    """
    where = where or stations.KITCHEN
    room = where.name
    tongue = f" Speak {language}." if language else ""
    anyone = name == display(ANYONE, where)
    if where.camera:
        here = "" if anyone else f", who is in {room} now"
        unseen = ""
    else:
        # Sent here by name, not seen here: nothing says who is in the room,
        # so the opening has to find out rather than assume.
        here = f" in {room}"
        unseen = (
            f" You are speaking through {where.device} in {room}, and you cannot see "
            "who is there"
            + (
                "; just speak to whoever is in the room."
                if anyone
                else f", so begin by addressing {name} by name. Do not ask whether "
                f"it is {name} or mention who else it might be; only if somebody "
                f"answers who says they are not {name}, ask them to pass it on."
            )
        )
    listen = (
        "Then stop and listen. The microphone is open, so if they say anything "
        "back — a question, an excuse, an answer, a change of subject — carry on "
        f"with them normally, the way a person standing in {room} would. This "
        "opens a conversation; it is not an announcement to be delivered and left."
    )
    if kind == "ask":
        asker = sender or roles.OWNER
        return (
            f"{asker} would like you to ask {name}{here} "
            f'the following: "{message}"{unseen} Ask it in your own words, '
            f"warmly and briefly, and say that {asker} wanted to know.{tongue} Do not "
            "mention the camera. When they answer, call errand_reply with "
            f"errand_id={errand_id} and their answer in a few plain words, then "
            f"tell them you will pass it on. If they do not want to answer, call "
            f"errand_reply saying so. {listen}"
        )
    if kind == "task":
        asker = sender or roles.OWNER
        arrived = f"they were in {room}, which they now are" if where.camera else f"you could, in {room}"
        return (
            f"{asker} asked you to do something for {name} as soon as {arrived}: "
            f'"{message}"{unseen} Use your tools to do it '
            "now, then tell them in a sentence what you have done and that "
            f"{asker} arranged it.{tongue} If it cannot be done, say so plainly. "
            f"Do not mention the camera. {listen}"
        )
    if own:
        # 2026-11-15: Alex's "remind me to give Dad his supplements" came
        # out as "Sir, I have a message from Alex for you".
        opening = (
            f"{name} asked you earlier to remind them of something at this point"
            + (f", and they are in {room} now" if where.camera else "")
            + ". Give it as the reminder they asked for: do not call it a "
            f"message, and do not say it comes from anyone.{unseen}"
        )
    elif sender:
        opening = (
            f"{sender} asked you earlier to pass something on to "
            f"{name}{here}. Say that it comes from {sender}.{unseen}"
        )
    else:
        # No sender was given, so none is invented. "Someone asked me to tell
        # you" is a worse answer than simply raising it, and it invites the
        # obvious follow-up that there is no honest reply to.
        opening = (
            (f"{name} is in {room}." if where.camera else unseen.strip())
            + " Raise the following yourself, as your own "
            "remark, and do not say that anybody asked you to mention it."
        )
    return (
        f"{opening} The point to get across — and this is the point, not a script "
        f'to read — is: "{message}" Put it in your own words, one or two spoken '
        "sentences, warm and unhurried. Do not recite it verbatim, do not announce "
        "it as a message, and do not mention the camera or how you know who is "
        f"there.{tongue} {listen}"
    )


def pending_note(errand_id: int, name: str, message: str, sender: str) -> str:
    """What the model has to keep in mind after asking an errand's question.

    The question itself rides on one response's instructions, which are gone
    by the time the answer comes: measured, the model heard "sì, ho mangiato
    la pasta" with no idea it was answering anything, and filed it in the
    habit diary instead. This note stays in the conversation.
    """
    return (
        f"[errand {errand_id}] You have just asked {name}, on {sender or roles.OWNER}'s "
        f'behalf: "{message}" Their next reply is the answer. Send it with '
        f"errand_reply, errand_id={errand_id}, as well as anything else it calls for."
    )


class Errands:
    """Delivers queued errands to whoever the camera says is in the room.

    Modelled on `Reminders`, and gated as narrowly: the recipient recognised
    right now, the errand still inside its window, and nobody mid-conversation.
    Anything missing and it waits for the next sweep. At a station without
    the camera there is nobody to recognise, so errands sent there are said
    as soon as nobody is talking to it.

    Lives inside the pipeline session, so it can only ever run while there is
    a voice to speak with. That is the right shape — when the display is down
    there is nothing to deliver *into*, and the errand should stay queued
    rather than be marked sent.
    """

    def __init__(self, presence, speak, busy, station: Station = stations.KITCHEN) -> None:
        self._presence = presence
        self._speak = speak
        self._busy = busy
        self._station = station
        # The station values this one delivers: its own, and at the camera's
        # station also those sent nowhere in particular.
        self._at = ("", station.id) if station.errands else (station.id,)
        self._watcher: asyncio.Task | None = None

    def start(self) -> None:
        if not self._watcher:
            self._watcher = asyncio.create_task(self._watch())

    async def stop(self) -> None:
        if self._watcher:
            self._watcher.cancel()
            self._watcher = None

    async def _watch(self) -> None:
        try:
            if revived := await asyncio.to_thread(_blocking_revive, self._at):
                logger.info(f"{revived} errand(s) requeued after a restart mid-delivery")
        except Exception as err:  # noqa: BLE001
            logger.warning(f"could not requeue interrupted errands: {err}")

        while True:
            await asyncio.sleep(WATCH_SECONDS)
            try:
                await asyncio.to_thread(_blocking_expire)
                # Collected here rather than in a task spawned at delivery.
                # That task had to live for the whole minute it was waiting on,
                # so a session renewal or a display reconnect in that window
                # cancelled it and the clip was lost with no way to notice.
                # From the sweep it is simply retried until it works.
                if self._station.camera:
                    await self._collect()
                if self._busy():
                    continue  # an errand is not worth talking over a conversation
                await self._deliver()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.warning(f"errand sweep failed: {err}")

    async def _collect(self) -> None:
        for errand in await asyncio.to_thread(_blocking_awaiting_clip):
            try:
                spoke_at = datetime.fromisoformat(errand["settled_at"])
            except (TypeError, ValueError):
                continue
            await capture_proof(errand["id"], spoke_at)

    async def _deliver(self) -> None:
        if self._station.camera:
            labels = tuple(self._presence.labels)
            in_view = getattr(self._presence, "people_in_view", None) or 0
            if not labels and in_view < 1:
                return
            errand = await asyncio.to_thread(_blocking_claim, labels, in_view >= 1, self._at)
        else:
            labels = ()
            errand = await asyncio.to_thread(_blocking_claim_at, self._station.id)
        if not errand:
            return

        profiles = people.load()
        person = profiles.get(errand["recipient"])
        name = display(errand["recipient"], self._station)
        if errand["recipient"] == ANYONE and labels:
            # "Whoever is in the kitchen" turned out to be someone the camera
            # knows, so the errand can be said to them by name, in their language.
            person = profiles.get(labels[0])
            name = person.call_them if person else labels[0]
        logger.info(
            f"delivering errand {errand['id']} ({errand.get('kind', 'tell')}) to {name} "
            f"at {self._station.id}"
        )
        lasting = (
            {"remember": pending_note(errand["id"], name, errand["message"], errand["sender"])}
            if errand.get("kind") == "ask"
            else {}
        )
        try:
            # The window has to be asked for explicitly. Leaving `listen` out
            # was a bug: it falls back to REPLY_WINDOW, which is 0, so the
            # errand was spoken and the microphone stayed shut — you had to
            # say "alexa" to answer a message addressed to you, which is the
            # one thing this should never feel like.
            await self._speak(
                instruct(
                    name=name,
                    language=person.language if person else "",
                    message=errand["message"],
                    sender=errand["sender"],
                    kind=errand.get("kind") or "tell",
                    errand_id=errand["id"],
                    where=self._station,
                    own=errand["recipient"] != ANYONE
                    and people.label_for(errand["sender"] or "") == errand["recipient"],
                ),
                listen=LISTEN_AFTER,
                **lasting,
            )
        except Exception as err:  # noqa: BLE001
            logger.warning(f"errand {errand['id']} could not be spoken, requeued: {err}")
            await asyncio.to_thread(_blocking_release, errand["id"])
            return

        # The clip is cut from the recording afterwards, by `_collect`, using
        # this timestamp. Nothing more to do here.
        await asyncio.to_thread(_blocking_settle, errand["id"], "delivered")
