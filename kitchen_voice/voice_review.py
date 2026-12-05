"""Alex listening back to the kitchen and saying who really spoke.

Every line heard in the kitchen keeps the audio it was transcribed from
(conversations.py, the `audio` table). The portal's Household → Voices lists
them; Alex picks any number, listens, and labels them all at once. There
is deliberately no labelling per line in the transcript: he asked on
2026-10-31 for a bulk review only.

A label does two things:

- the transcript says so: the line's `who` becomes the label, and the
  conversation's people follow, so reports and summaries go by who actually
  spoke rather than by who the voice model guessed;
- the kitchen's voice profiles learn from it. Only the kitchen process writes
  the profiles (it keeps them in memory, and a second writer would be
  overwritten by its next sample), so the portal only records the label and
  the kitchen applies it within `APPLY_EVERY` seconds (`apply`). A sample the
  camera had put in the wrong profile is taken out of it; one labelled
  NOT_A_PERSON (the radio, the television, Iris herself) goes into none.

The audio goes after conversations.AUDIO_DAYS whether labelled or not; what
a profile learnt from it is the embedding, which stays.
"""

from __future__ import annotations

import asyncio
import io
import json
import wave
from contextlib import closing
from datetime import timedelta

import numpy as np
from loguru import logger

import conversations
import people
from speaker import MIN_SECONDS, VoicePrints

NOT_A_PERSON = "-"
APPLY_EVERY = 60.0
MAX_LIST = 500


def _connect():
    return conversations._connect()


def _vector(blob: bytes | None) -> np.ndarray | None:
    return np.frombuffer(blob, dtype=np.float32).copy() if blob else None


def _state(row) -> str:
    if not row["label"]:
        return "unlabelled"
    if row["trained"] != row["label"]:
        return "queued"
    return row["note"] or ("not a person" if row["label"] == NOT_A_PERSON else "in profile")


def items(days: int = 7, show: str = "unlabelled", station: str | None = None) -> list[dict]:
    """The utterances with audio, newest first. `show`: unlabelled, labelled
    or all."""
    since = (conversations._now() - timedelta(days=days)).isoformat(timespec="seconds")
    where = {"unlabelled": "AND a.label IS NULL", "labelled": "AND a.label IS NOT NULL"}.get(show, "")
    args: list = [since]
    if station:
        where += " AND c.station = ?"
        args.append(station)
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT a.line, a.seconds, a.heard_as, a.scores, a.learned, a.label, a.labelled, a.trained, a.note, "
            "a.vector IS NOT NULL AS embedded, l.at, l.who, l.text, c.id AS conversation, c.station "
            "FROM audio a JOIN lines l ON l.id = a.line JOIN conversations c ON c.id = l.conversation "
            f"WHERE l.at >= ? {where} ORDER BY l.at DESC, l.id DESC LIMIT {MAX_LIST}",
            args,
        ).fetchall()
    return [{
        "id": r["line"], "at": r["at"], "text": r["text"], "seconds": r["seconds"],
        "heard_as": r["heard_as"], "scores": json.loads(r["scores"] or "{}"),
        "label": r["label"], "labelled": r["labelled"], "state": _state(r),
        "trainable": bool(r["embedded"]) or r["seconds"] >= MIN_SECONDS,
        "conversation": f"voice:{r['conversation']}", "station": r["station"],
    } for r in rows]


def counts(days: int = 7) -> dict:
    since = (conversations._now() - timedelta(days=days)).isoformat(timespec="seconds")
    with closing(_connect()) as db:
        r = db.execute(
            "SELECT COUNT(*) AS n, SUM(a.label IS NULL) AS unlabelled, "
            "SUM(a.label IS NOT NULL AND (a.trained IS NULL OR a.trained != a.label)) AS queued "
            "FROM audio a JOIN lines l ON l.id = a.line WHERE l.at >= ?",
            (since,),
        ).fetchone()
    return {"all": r["n"] or 0, "unlabelled": r["unlabelled"] or 0, "queued": r["queued"] or 0}


def wav(line: int) -> bytes | None:
    """One line's audio as a WAV file."""
    with closing(_connect()) as db:
        r = db.execute("SELECT rate, pcm FROM audio WHERE line = ?", (line,)).fetchone()
    if not r:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(r["rate"])
        w.writeframes(r["pcm"])
    return out.getvalue()


def lines_with_audio(conversation: int) -> set[int]:
    with closing(_connect()) as db:
        return {r[0] for r in db.execute(
            "SELECT a.line FROM audio a JOIN lines l ON l.id = a.line WHERE l.conversation = ?", (conversation,)
        )}


def choices(prints: VoicePrints | None = None) -> list[dict]:
    """Who a line can be said to be: everyone in people.yaml, and anyone with
    a kitchen voice profile."""
    known = dict.fromkeys(people.load())
    if prints is not None:
        known.update(dict.fromkeys(prints.stored()))
    return [{"label": label, "name": people.spoken_names((label,))[0]} for label in known]


def clean_label(label: str | None) -> str | None:
    if label is None or not label.strip():
        return None
    label = " ".join(label.split())
    if label == NOT_A_PERSON:
        return label
    if len(label) > 40 or not any(c.isalpha() for c in label):
        raise ValueError("A name, please.")
    return people.label_for(label)


def label(lines: list[int], who: str | None) -> dict:
    """Say who spoke `lines`; None takes the label back off. The text says so
    at once; the voice profiles learn it at the kitchen's next `apply`."""
    who = clean_label(who)
    ids = sorted({int(i) for i in lines})
    if not ids:
        return {"labelled": 0}
    stamp = conversations._now().isoformat(timespec="seconds")
    marks = ",".join("?" * len(ids))
    with closing(_connect()) as db, db:
        found = [r[0] for r in db.execute(f"SELECT line FROM audio WHERE line IN ({marks})", ids)]
        if not found:
            return {"labelled": 0}
        marks = ",".join("?" * len(found))
        db.execute(f"UPDATE audio SET label = ?, labelled = ? WHERE line IN ({marks})",
                   (who, stamp if who else None, *found))
        if who and who != NOT_A_PERSON:
            db.execute(f"UPDATE lines SET who = ? WHERE id IN ({marks})", (who, *found))
        else:
            # Unlabelled, or nobody: the line goes back to who the voice
            # model took it for, or to nobody at all.
            db.execute(
                f"UPDATE lines SET who = CASE WHEN ? IS NULL THEN COALESCE("
                f"(SELECT heard_as FROM audio WHERE audio.line = lines.id), ?) ELSE ? END "
                f"WHERE id IN ({marks})",
                (who, conversations.SOMEONE, conversations.SOMEONE, *found),
            )
        convs = [r[0] for r in db.execute(f"SELECT DISTINCT conversation FROM lines WHERE id IN ({marks})", found)]
        for c in convs:
            spoke = sorted({r[0] for r in db.execute("SELECT who FROM lines WHERE conversation = ?", (c,))}
                           - {conversations.IRIS, conversations.SOMEONE})
            db.execute("UPDATE conversations SET people = ? WHERE id = ?", (",".join(spoke), c))
    logger.info(f"voice review: {len(found)} lines labelled {who or '(cleared)'}")
    return {"labelled": len(found), "label": who}


async def apply(prints: VoicePrints) -> dict:
    """Bring the voice profiles in line with the labels: the kitchen process,
    the profiles' only writer, runs this."""
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT line, rate, seconds, pcm, vector, learned, label, trained FROM audio "
            "WHERE label IS NOT NULL AND (trained IS NULL OR trained != label) ORDER BY line"
        ).fetchall()
    done = {"added": 0, "moved": 0, "too_short": 0, "already": 0}
    for r in rows:
        vector = _vector(r["vector"])
        if vector is None and r["seconds"] >= MIN_SECONDS:
            audio = np.frombuffer(r["pcm"], dtype=np.int16).astype(np.float32) / 32768.0
            try:
                vector = await prints.embed(audio, r["rate"])
            except Exception as err:  # noqa: BLE001
                logger.warning(f"voice review: could not embed line {r['line']}: {err}")
                continue
        note = None
        if vector is None:
            note = "too short to learn from"
            done["too_short"] += 1
        else:
            # Wherever it went before, by the camera's say-so or an earlier
            # label, it comes out of there first.
            for was in {r["learned"], r["trained"]} - {None, NOT_A_PERSON, r["label"]}:
                if prints.remove(was, vector):
                    done["moved"] += 1
                    logger.info(f"voice review: a sample taken back out of {was}'s profile")
            if r["label"] == r["learned"]:
                note = "in profile already"
                done["already"] += 1
            elif r["label"] != NOT_A_PERSON:
                count = prints.add(r["label"], vector)
                done["added"] += 1
                logger.info(f"voice review: a sample added to {r['label']}'s profile ({count} now)")
        learned = r["label"] if vector is not None and r["label"] != NOT_A_PERSON else None
        with closing(_connect()) as db, db:
            db.execute(
                "UPDATE audio SET trained = ?, note = ?, learned = ?, "
                "vector = COALESCE(vector, ?) WHERE line = ? AND label = ?",
                (r["label"], note, learned, vector.astype(np.float32).tobytes() if vector is not None else None,
                 r["line"], r["label"]),
            )
    return done


_applier: asyncio.Task | None = None


async def _keep_applying(prints: VoicePrints) -> None:
    while True:
        try:
            await apply(prints)
        except Exception as err:  # noqa: BLE001
            logger.warning(f"voice review: could not apply labels, trying again later: {err}")
        await asyncio.sleep(APPLY_EVERY)


def start(prints: VoicePrints) -> None:
    """Once per process, from inside the event loop, with the kitchen's profiles."""
    global _applier
    if _applier is None or _applier.done():
        _applier = asyncio.get_running_loop().create_task(_keep_applying(prints))
