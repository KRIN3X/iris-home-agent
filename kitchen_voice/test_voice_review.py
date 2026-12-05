#!/usr/bin/env python3
"""Checks for the kitchen's kept audio and the bulk voice review.

    ./.venv/bin/python test_voice_review.py

No network, no microphone, no model: the turns are made up, the databases and
the voice store are temporary, and embedding is a function here.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import io
import sqlite3
import tempfile
import wave
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import conversations
import voice_review
from speaker import Speaker, Turn, VoicePrints, VoiceTap

passed = failed = 0
NONNO, ALEX = "Grandpa", "Alex"
RATE = 16000


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


class Clock:
    def __init__(self, at: datetime) -> None:
        self.at = at
        self.mono = 1000.0

    def tick(self, seconds: float) -> None:
        self.at += timedelta(seconds=seconds)
        self.mono += seconds


class Tap:
    """The part of VoiceTap a Recorder uses, over hand-made turns."""

    claim_turns = VoiceTap.claim_turns

    def __init__(self) -> None:
        self._history: deque[Turn] = deque(maxlen=8)

    def turn(self, clock: Clock, seconds: float, label: str | None, vector=None, learned=None) -> Turn:
        pcm = (np.full(int(seconds * RATE), len(self._history) + 1, dtype=np.int16)).tobytes()
        t = Turn(clock.mono, vector=vector, label=label, learned=learned, pcm=pcm, rate=RATE,
                 scores={label: 0.7} if label and vector is not None else None)
        self._history.append(t)
        return t


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(256).astype(np.float32)
    return v / np.linalg.norm(v)


def voice(*labels: str | None):
    queue = list(labels)

    async def identify() -> Speaker:
        label = queue.pop(0) if len(queue) > 1 else queue[0]
        return Speaker(label, "voice" if label else "unknown", "test")

    return identify


def rows(sql: str, *args) -> list[tuple]:
    with sqlite3.connect(conversations.DB) as db:
        return db.execute(sql, args).fetchall()


async def recording(clock: Clock) -> dict[str, int]:
    print("\nrecording: each line with the audio it was heard from")
    tap = Tap()
    rec = conversations.Recorder("kitchen", identify=voice(NONNO, NONNO, None), present=lambda: (),
                                 audio=tap.claim_turns)
    noise = tap.turn(clock, 0.4, None)  # a cough, long before anything was said
    clock.tick(20)
    first = tap.turn(clock, 2.0, NONNO, unit(1), learned=NONNO)
    clock.tick(0.5)
    rec.heard("Che tempo fa")
    clock.tick(0.3)
    rec.heard("Che tempo fa oggi?")
    clock.tick(1)
    rec.said("Sole tutto il giorno.")
    await asyncio.sleep(0.05)
    clock.tick(3)
    a = tap.turn(clock, 1.5, NONNO, unit(2))
    clock.tick(1)
    b = tap.turn(clock, 0.6, None)  # too short to embed: no vector
    clock.tick(0.4)
    rec.heard("E domani? Piove?")
    clock.tick(1)
    rec.said("Domani piove.")
    await asyncio.sleep(0.05)
    clock.tick(2)
    late = tap.turn(clock, 1.2, None, unit(3))
    clock.tick(0.2)
    rec.heard("Grazie.")
    await rec.end()

    got = rows("SELECT l.id, l.who, l.text, a.seconds, a.heard_as, a.learned, a.vector IS NOT NULL "
               "FROM lines l LEFT JOIN audio a ON a.line = l.id ORDER BY l.at, l.id")
    check("person's lines have audio, Iris's none",
          [(r[1], r[3] is not None) for r in got],
          [(NONNO, True), ("Iris", False), (NONNO, True), ("Iris", False), ("?", True)])
    check("the first line has its own turn, not the cough twenty seconds before",
          (got[0][3], got[0][4], got[0][5], got[0][6]), (2.0, NONNO, NONNO, 1))
    check("two turns heard as one line: both their audio, the embedded one stands for it",
          (got[2][3], got[2][4], got[2][6]), (round(1.5 + 0.6, 2), NONNO, 1))
    check("no turn is anybody else's", (noise.claimed, first.claimed, a.claimed, b.claimed, late.claimed),
          (False, True, True, True, True))
    check("nobody recognised but there is audio: kept, for the review",
          rows("SELECT people, ended IS NOT NULL FROM conversations"), [(NONNO, 1)])

    rec2 = conversations.Recorder("kitchen", identify=voice(None), audio=tap.claim_turns)
    clock.tick(120)
    tap.turn(clock, 1.8, None, unit(4))
    clock.tick(0.3)
    rec2.heard("Chi sei?")
    clock.tick(1)
    rec2.said("Sono Iris.")
    await rec2.end()
    check("a stranger's conversation is kept too, with nobody in it",
          rows("SELECT people FROM conversations ORDER BY id")[-1], ("",))
    rec3 = conversations.Recorder("kitchen", identify=voice(None), audio=lambda *_: [])
    clock.tick(120)
    rec3.heard("Ehi")
    clock.tick(1)
    rec3.said("Sì?")
    await rec3.end()
    check("nobody and no audio: still dropped", len(rows("SELECT id FROM conversations")), 2)
    ids = {"first": got[0][0], "pair": got[2][0], "late": got[4][0],
           "stranger": rows("SELECT a.line FROM audio a ORDER BY a.line DESC LIMIT 1")[0][0]}

    # 2026-10-31 17:03: the first line was only written when the second
    # utterance arrived, and its audio window ran up to then.
    rec4 = conversations.Recorder("kitchen", identify=voice(None), audio=tap.claim_turns)
    clock.tick(120)
    tap.turn(clock, 1.6, None, unit(5))
    clock.tick(0.2)
    rec4.heard("I'm going to go to")
    clock.tick(0.1)
    rec4.heard("I'm going to go to the store.")
    clock.tick(1.5)
    tap.turn(clock, 2.0, None, unit(6))
    clock.tick(0.2)
    rec4.heard("I'm going to go to the bathroom.")
    await rec4.end()
    check("back-to-back utterances: each line has only its own turn",
          rows("SELECT a.seconds FROM lines l JOIN audio a ON a.line = l.id ORDER BY l.id DESC LIMIT 2"),
          [(2.0,), (1.6,)])
    with sqlite3.connect(conversations.DB) as db:
        last = db.execute("SELECT MAX(id) FROM conversations").fetchone()[0]
        db.execute("DELETE FROM audio WHERE line IN (SELECT id FROM lines WHERE conversation = ?)", (last,))
        db.execute("DELETE FROM lines WHERE conversation = ?", (last,))
        db.execute("DELETE FROM conversations WHERE id = ?", (last,))
    return ids


def listing(ids: dict[str, int]) -> None:
    print("\nthe review list and the audio")
    shown = voice_review.items(days=30)
    check("unlabelled, newest first", [i["id"] for i in shown],
          [ids["stranger"], ids["late"], ids["pair"], ids["first"]])
    check("with what it was heard as and the text", (shown[-1]["heard_as"], shown[-1]["text"]),
          (NONNO, "Che tempo fa oggi?"))
    check("counts", voice_review.counts(30), {"all": 4, "unlabelled": 4, "queued": 0})
    data = voice_review.wav(ids["first"])
    with wave.open(io.BytesIO(data)) as w:
        check("a WAV of the line's own audio", (w.getframerate(), w.getnchannels(), w.getnframes()),
              (RATE, 1, 2 * RATE))
    check("no such line, no audio", voice_review.wav(99999), None)
    check("the lines of a conversation that have audio",
          voice_review.lines_with_audio(rows("SELECT conversation FROM lines WHERE id = ?", ids["first"])[0][0]),
          {ids["first"], ids["pair"], ids["late"]})


def labelling(ids: dict[str, int]) -> None:
    print("\nlabelling in bulk")
    check("Nonno is Grandpa", voice_review.clean_label("Nonno"), NONNO)
    try:
        voice_review.clean_label("1234")
        check("a number is not a name", "accepted", "refused")
    except ValueError:
        check("a number is not a name", "refused", "refused")
    out = voice_review.label([ids["late"], ids["stranger"], 99999], "Visitor")
    check("two lines labelled at once; an unknown id ignored", out, {"labelled": 2, "label": "Visitor"})
    check("the transcript says who it really was",
          rows("SELECT who FROM lines WHERE id IN (?, ?) ORDER BY id", ids["late"], ids["stranger"]),
          [("Visitor",), ("Visitor",)])
    check("and so do the conversations' people",
          rows("SELECT people FROM conversations ORDER BY id"), [(f"{NONNO},Visitor",), ("Visitor",)])
    check("now queued for the voice profiles", voice_review.counts(30)["queued"], 2)
    check("labelled ones leave the unlabelled list",
          [i["id"] for i in voice_review.items(days=30)], [ids["pair"], ids["first"]])
    voice_review.label([ids["stranger"]], None)
    check("a label taken back: the line is who it was heard as",
          (rows("SELECT who FROM lines WHERE id = ?", ids["stranger"]), rows("SELECT people FROM conversations ORDER BY id")[-1]),
          ([("?",)], ("",)))
    voice_review.label([ids["stranger"]], voice_review.NOT_A_PERSON)
    check("not a person: nobody said it", rows("SELECT who FROM lines WHERE id = ?", ids["stranger"]), [("?",)])


async def training(ids: dict[str, int], box: Path) -> None:
    print("\nthe kitchen learning from the labels")
    prints = VoicePrints(store=box / "voices")
    embedded: list[int] = []

    async def embed(audio, rate=RATE):
        embedded.append(len(audio))
        return unit(9)

    prints.embed = embed
    for seed in (11, 12, 13):
        prints.add(ALEX, unit(seed))
    prints.add(NONNO, unit(1))  # the camera put the first line in Nonno's profile
    for seed in (21, 22):
        prints.add(NONNO, unit(seed))
    prints.add("Visitor", unit(5))

    voice_review.label([ids["first"]], ALEX)  # it was Alex, not Nonno
    voice_review.label([ids["pair"]], NONNO)
    done = await voice_review.apply(prints)
    check("the run", done, {"added": 3, "moved": 1, "too_short": 0, "already": 0})
    check("Alex's profile has the sample", len(prints.stored()[ALEX]), 4)
    check("and Nonno's lost the one the camera gave it", bool((prints.stored()[NONNO] @ unit(1) > 0.999).any()), False)
    check("Nonno's gained the line labelled his", len(prints.stored()[NONNO]), 3)
    check("Visitor's gained hers", len(prints.stored()["Visitor"]), 2)
    check("nothing to embed again: the turn's own vectors were used", embedded, [])
    check("nothing queued any more", voice_review.counts(30)["queued"], 0)
    check("each shows where it went",
          {i["id"]: i["state"] for i in voice_review.items(days=30, show="labelled")},
          {ids["first"]: "in profile", ids["pair"]: "in profile", ids["late"]: "in profile",
           ids["stranger"]: "not a person"})
    check("a second run changes nothing", await voice_review.apply(prints),
          {"added": 0, "moved": 0, "too_short": 0, "already": 0})

    voice_review.label([ids["first"]], NONNO)  # changed his mind
    await voice_review.apply(prints)
    check("relabelled: out of Alex's, into Nonno's",
          (len(prints.stored()[ALEX]), bool((prints.stored()[NONNO] @ unit(1) > 0.999).any())), (3, True))
    voice_review.label([ids["first"]], NONNO)
    check("labelling it the same again queues nothing", await voice_review.apply(prints),
          {"added": 0, "moved": 0, "too_short": 0, "already": 0})

    with sqlite3.connect(conversations.DB) as db:
        db.execute("UPDATE audio SET vector = NULL, learned = NULL, label = ?, trained = NULL WHERE line = ?",
                   ("Visitor", ids["stranger"]))
    await voice_review.apply(prints)
    check("no vector kept: embedded from the audio", (len(embedded), len(prints.stored()["Visitor"])), (1, 3))
    with sqlite3.connect(conversations.DB) as db:
        db.execute("UPDATE audio SET vector = NULL, learned = NULL, seconds = 0.5, label = ?, trained = NULL "
                   "WHERE line = ?", (ALEX, ids["stranger"]))
    out = await voice_review.apply(prints)
    check("too short to learn from: noted, not learnt", (out["too_short"], len(embedded)), (1, 1))
    check("and shown so", {i["id"]: i["state"] for i in voice_review.items(30, "labelled")}[ids["stranger"]],
          "too short to learn from")

    voice_review.label([ids["late"]], voice_review.NOT_A_PERSON)  # it was the radio after all
    await voice_review.apply(prints)
    check("not a person: taken out of the profile it was in, into none",
          bool((prints.stored()["Visitor"] @ unit(3) > 0.999).any()), False)
    reread = VoicePrints(store=box / "voices")
    check("the profiles on disk say the same", {k: len(v) for k, v in reread.stored().items()},
          {k: len(v) for k, v in prints.stored().items()})


def portal(ids: dict[str, int], box: Path) -> None:
    print("\nthe portal: listing, listening, labelling")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "iris_portal"))
    from fastapi.testclient import TestClient

    import household
    import server

    real = server.store.load
    who = {"operator": household.owner()}
    server.store.load = lambda: {**real(), **who}
    server.speaker.VoicePrints = lambda: VoicePrints(store=box / "voices")
    real_db, server.data.CONVERSATIONS = server.data.CONVERSATIONS, conversations.DB
    try:
        client = TestClient(server.app, client=("127.0.0.1", 50000))
        got = client.get("/api/voices?days=30&show=all").json()
        check("the list, with everyone to choose from",
              (len(got["items"]), got["can_edit"], "Visitor" in [p["label"] for p in got["people"]]), (4, True, True))
        check("a bad filter refused", client.get("/api/voices?show=everything").status_code, 400)
        res = client.get(f"/api/voices/{ids['pair']}.wav")
        check("a line's audio, as a WAV", (res.status_code, res.headers["content-type"], res.content[:4]),
              (200, "audio/wav", b"RIFF"))
        check("no audio, 404", client.get("/api/voices/99999.wav").status_code, 404)
        res = client.post("/api/voices/label", json={"lines": [ids["pair"]], "label": ALEX})
        check("labelled in bulk", (res.status_code, res.json()), (200, {"labelled": 1, "label": ALEX}))
        check("rubbish ids refused", client.post("/api/voices/label", json={"lines": "all", "label": NONNO}).status_code, 400)
        check("a number is not a name",
              client.post("/api/voices/label", json={"lines": [ids["pair"]], "label": "42"}).status_code, 400)
        conv = rows("SELECT conversation FROM lines WHERE id = ?", ids["pair"])[0][0]
        lines = client.get(f"/api/conversation/voice:{conv}").json()["lines"]
        check("the conversation's lines point at their audio, Iris's at none",
              [(l["who"], l.get("audio")) for l in lines][:4],
              [(NONNO, ids["first"]), ("Iris", None), (ALEX, ids["pair"]), ("Iris", None)])
        who["operator"] = "Marta"
        check("only the owner may label",
              client.post("/api/voices/label", json={"lines": [ids["pair"]], "label": NONNO}).status_code, 403)
        check("and the line is as he left it", rows("SELECT label FROM audio WHERE line = ?", ids["pair"]),
              [(ALEX,)])
        check("others see the list, read-only", client.get("/api/voices?days=30").json()["can_edit"], False)
        res = TestClient(server.app, client=("8.8.8.8", 50000)).get(f"/api/voices/{ids['pair']}.wav")
        check("nothing off the LAN", res.status_code, 403)
    finally:
        server.store.load = real
        server.data.CONVERSATIONS = real_db


def retention(clock: Clock) -> None:
    print("\nretention")
    lines = len(rows("SELECT id FROM lines"))
    clock.tick(86400 * (conversations.AUDIO_DAYS + 1))
    gone = conversations._drop_audio_before(clock.at - timedelta(days=conversations.AUDIO_DAYS))
    check("audio past AUDIO_DAYS goes", (gone, len(rows("SELECT line FROM audio"))), (4, 0))
    check("the text stays, until FULL_DAYS lets it go", len(rows("SELECT id FROM lines")), lines)
    check("audio never kept longer than the text", conversations.AUDIO_DAYS <= conversations.FULL_DAYS, True)
    with sqlite3.connect(conversations.DB) as db:
        db.execute("PRAGMA foreign_keys = ON")
        cid = db.execute("SELECT id FROM conversations LIMIT 1").fetchone()[0]
        line = db.execute("SELECT id FROM lines WHERE conversation = ? LIMIT 1", (cid,)).fetchone()[0]
        db.execute("INSERT INTO audio (line, rate, seconds, pcm) VALUES (?, 16000, 0.1, x'0000')", (line,))
        db.execute("DELETE FROM conversations WHERE id = ?", (cid,))
    check("a conversation let go takes its audio with it",
          rows("SELECT COUNT(*) FROM audio WHERE line = ?", line), [(0,)])


async def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        box = Path(tmp)
        conversations.DB = box / "conversations.db"
        clock = Clock(datetime.now() - timedelta(days=1))
        conversations._now = lambda: clock.at
        conversations._clock = lambda: clock.mono
        ids = await recording(clock)
        listing(ids)
        labelling(ids)
        await training(ids, box)
        portal(ids, box)
        retention(clock)
        check("the store is private", oct(conversations.DB.stat().st_mode & 0o777), "0o600")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
