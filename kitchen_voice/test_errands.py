#!/usr/bin/env python3
"""Checks for the errand queue. No network, no model, no API key.

    ./.venv/bin/python test_errands.py

The cases worth having are the ones where a bug is expensive rather than
visible: an errand delivered to the wrong person, delivered twice, reported
twice, or silently stranded.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import errands
import people
import stations

PROFILES = """
Grandpa:
  call_them: Nonno
  relation: Alex's father
  also_called: [dad, nonno]
  language: Italian
Alex:
  call_them: Alex
"""

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def claims(what: str, got, want: str) -> None:
    global passed, failed
    if want.lower() in str(got).lower():
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}: {want!r} missing from {got!r}")


def fresh(home: Path) -> None:
    """Point every module-level path at a throwaway directory."""
    profiles = home / "people.yaml"
    profiles.write_text(PROFILES)
    people.PROFILES = profiles
    people._cache = people._Cache()  # a stale key would keep the last test's file
    errands.DB = home / "errands.db"
    errands.PROOF = home / "proof"
    # Deliberately unreachable, so `recognisable()` falls back to the profiles
    # above. Otherwise these cases would pass or fail on whether the Frigate
    # container happens to be up and who happens to be enrolled in it.
    errands.FACES = "http://127.0.0.1:1/api/faces"


def _iso(when: datetime) -> str:
    return when.isoformat(timespec="seconds")


class FakePresence:
    def __init__(self, labels=()) -> None:
        self.labels = list(labels)


def main() -> int:
    print("the store")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        queued = errands.queue("dad", "take his morning tablet", "Alex")
        check("'dad' resolves to Frigate's label", queued["for"], "Nonno")
        check("a described face is flagged as such", queued["described"], True)
        check("mode 0600 on the new database", oct(errands.DB.stat().st_mode)[-3:], "600")

        stranger = errands.queue("the postman", "hello")
        claims("a face nobody enrolled is refused outright", stranger.get("error"), "never")
        claims("and the refusal says who it could go to", stranger.get("error"), "Nonno")
        check("so nothing undeliverable is stored", len(errands.recent()), 1)

        check("an empty message is refused", "error" in errands.queue("dad", "   "), True)

    print("\ndelivery is for the right person only")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "take his pill", "Alex")
        check("nobody in the room, nothing claimed", errands._blocking_claim(()), None)
        check(
            "somebody else in the room, nothing claimed",
            errands._blocking_claim(("Rosa",)),
            None,
        )
        taken = errands._blocking_claim(("Grandpa",))
        check("the recipient is recognised, it is claimed", taken["message"], "take his pill")
        check("claimed once only", errands._blocking_claim(("Grandpa",)), None)

    print("\na claim that could not be spoken comes back")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "lunch is in the fridge")
        errands._blocking_claim(("Grandpa",))
        check("mid-delivery, nothing else can take it", errands._blocking_claim(("Grandpa",)), None)
        errands._blocking_release(1)
        check(
            "released, it is deliverable again",
            errands._blocking_claim(("Grandpa",))["id"],
            1,
        )
        errands._blocking_claim(("Grandpa",))  # leave it stuck in 'delivering'
        check("a restart requeues it", errands._blocking_revive(), 1)
        check("and then it delivers", errands._blocking_claim(("Grandpa",))["id"], 1)

    print("\nexpiry")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "this morning's pill", "Alex", hours=0.1)
        # Reach into the row rather than wait six minutes.
        stale = (datetime.now() - timedelta(minutes=1)).isoformat(timespec="seconds")
        import sqlite3

        with sqlite3.connect(errands.DB) as db:
            db.execute("UPDATE errands SET expires_at = ?", (stale,))
        check("the window closes", errands.expire_now(), 1)
        check("an expired errand is not delivered", errands._blocking_claim(("Grandpa",)), None)
        report = errands.take_report()
        check("it is reported back", report[0]["state"], "expired")

    print("\nreports are consumed exactly once")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "pill", "Alex")
        errands._blocking_claim(("Grandpa",))
        errands._blocking_settle(1, "delivered")
        # With the clip attached, as it would be by the time this is reported.
        # Without it the receipt is deliberately withheld — see "the receipt
        # waits for the clip".
        errands._blocking_proof(1, "/tmp/reaction.mp4")
        check("peeking does not consume", len(errands.take_report(peek=True)), 1)
        check("still there after a peek", len(errands.take_report(peek=True)), 1)
        check("reported once", len(errands.take_report()), 1)
        check("and not twice", len(errands.take_report()), 0)
        check("nothing left outstanding", errands.outstanding(), [])

    print("\nreading a time")
    noon = datetime(2026, 10, 6, 12, 0, 0)
    check("nothing means as soon as they are seen", errands.when_from("", noon), None)
    check("'now' too", errands.when_from("now", noon), None)
    check("'5m'", errands.when_from("5m", noon), noon + timedelta(minutes=5))
    check("'in 20 minutes'", errands.when_from("in 20 minutes", noon), noon + timedelta(minutes=20))
    check("'2h'", errands.when_from("2h", noon), noon + timedelta(hours=2))
    check("'at 15:30'", errands.when_from("at 15:30", noon), noon.replace(hour=15, minute=30))
    check("'8am' has gone, so tomorrow", errands.when_from("8am", noon), datetime(2026, 10, 7, 8))
    check("'8pm' is still today", errands.when_from("8pm", noon), noon.replace(hour=20))
    check("'12am' is midnight tonight", errands.when_from("12am", noon), datetime(2026, 10, 7, 0))
    check(
        "'tomorrow 07:30'",
        errands.when_from("tomorrow 07:30", noon),
        datetime(2026, 10, 7, 7, 30),
    )
    check("an ISO timestamp", errands.when_from("2026-10-08T09:15", noon), datetime(2026, 10, 8, 9, 15))
    for nonsense in ("half past elevenish", "25:00", "tomorrow in 5m"):
        try:
            errands.when_from(nonsense, noon)
            check(f"{nonsense!r} is refused", "accepted", "refused")
        except ValueError:
            check(f"{nonsense!r} is refused", "refused", "refused")

    print("\nholding an errand back")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        soon = datetime.now() + timedelta(minutes=5)
        queued = errands.queue("Nonno", "the pill", "Alex", after=soon)
        check("the hold is reported back", bool(queued["not_before"]), True)
        check("he is there, but it is too early", errands._blocking_claim(("Grandpa",)), None)

        # Wind the clock forward rather than wait five minutes.
        import sqlite3

        past = (datetime.now() - timedelta(seconds=1)).isoformat(timespec="seconds")
        with sqlite3.connect(errands.DB) as db:
            db.execute("UPDATE errands SET not_before = ?", (past,))
        check("once the time comes, it delivers", errands._blocking_claim(("Grandpa",))["id"], 1)

    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        # The bug this guards: an 8-hour window measured from now would have
        # closed long before an 07:30 errand sent the night before came due.
        morning = datetime.now() + timedelta(hours=10)
        errands.queue("Nonno", "the pill", "Alex", after=morning, hours=4)
        row = errands.recent(1)[0]
        check(
            "the window opens when it becomes deliverable, not when it was sent",
            datetime.fromisoformat(row["expires_at"]) > datetime.fromisoformat(row["not_before"]),
            True,
        )
        check("so a held errand is not expired early", errands.expire_now(), 0)

    print("\nthe instruction is a brief, not a script")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        attributed = errands.instruct("Nonno", "Italian", "take his pill", "Alex")
        claims("names the sender", attributed, "comes from Alex")
        claims("names the language", attributed, "Speak Italian")
        claims("forbids reciting", attributed, "not a script")
        claims("forbids announcing it as a message", attributed, "do not announce")
        claims("keeps the camera out of it", attributed, "do not mention the camera")

        quiet = errands.instruct("Nonno", "", "lunch is ready", "")
        check("no sender invented", "comes from" in quiet, False)
        claims("and attribution is forbidden outright", quiet, "do not say that anybody asked")
        claims("raised as its own remark", quiet, "your own remark")
        check("no language forced when none is known", "Speak " in quiet, False)

    print("\nthe watcher")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "take his pill", "Alex")
        said: list[str] = []

        async def speak(instruction, listen=None):
            said.append(instruction)

        async def run(labels, busy):
            watcher = errands.Errands(
                presence=FakePresence(labels), speak=speak, busy=lambda: busy
            )
            # Drive one sweep directly; the loop itself is just a sleep.
            if not busy:
                await watcher._deliver()

        asyncio.run(run(["Rosa"], False))
        check("wrong person present, nothing said", said, [])

        asyncio.run(run(["Grandpa"], True))
        check("mid-conversation, nothing said", said, [])

        asyncio.run(run(["Grandpa"], False))
        check("the right person, and it speaks", len(said), 1)
        claims("in his own language", said[0], "Speak Italian")
        check("marked delivered", errands.recent(1)[0]["state"], "delivered")

        asyncio.run(run(["Grandpa"], False))
        check("and never again", len(said), 1)

        note = errands.delivered_note(("Grandpa",), stations.KITCHEN) or ""
        claims("a later wake is told it was already passed on", note, "Alex's message for Nonno: \"take his pill\"")
        claims("and not to say it again", note, "Do not bring any of them up again")
        check("somebody else, at another station, is told nothing",
              errands.delivered_note(("Rosa",), stations.station("bedroom")), None)
        check("nor anyone hours later",
              errands.delivered_note(("Grandpa",), stations.KITCHEN, datetime.now() + timedelta(hours=4)), None)

        said.clear()
        errands.queue("Alex", "give Nonno his supplements", "Alex")
        asyncio.run(run(["Alex"], False))
        claims("a reminder left for oneself is given as theirs", said[0] if said else "", "remind them of something")
        check("not as a message from them", "Say that it comes from" in (said[0] if said else ""), False)
        claims("and is remembered as such", errands.delivered_note(("Alex",), stations.KITCHEN) or "",
               "the reminder Alex asked you for")

    print("\nthe reaction clip")
    spoke = datetime(2026, 10, 6, 21, 59, 32)
    url = errands.clip_url(spoke)
    base = int(spoke.timestamp())
    claims("asks Frigate for a window", url, "/start/")
    check(
        "it opens a few seconds before it spoke",
        f"start/{base - int(errands.PROOF_LEAD)}/" in url,
        True,
    )
    check(
        "and runs a minute past it",
        f"end/{base + int(errands.PROOF_SECONDS)}/" in url,
        True,
    )

    print("\nthe clip is collected after the fact, and retried")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "the pill", "Alex")
        errands._blocking_claim(("Grandpa",))
        errands._blocking_settle(1, "delivered")
        check(
            "nothing to collect while the minute is still running",
            errands._blocking_awaiting_clip(),
            [],
        )

        import sqlite3

        def settled_seconds_ago(seconds: float) -> None:
            when = _iso(datetime.now() - timedelta(seconds=seconds))
            with sqlite3.connect(errands.DB) as db:
                db.execute("UPDATE errands SET settled_at = ?", (when,))

        settled_seconds_ago(errands.PROOF_SECONDS + errands.PROOF_SETTLE + 5)
        check("once elapsed, it is waiting for a clip", len(errands._blocking_awaiting_clip()), 1)
        check(
            "still waiting on the next sweep, so a failure retries",
            len(errands._blocking_awaiting_clip()),
            1,
        )

        errands._blocking_proof(1, "/tmp/reaction.mp4")
        check("once it has a clip it is left alone", errands._blocking_awaiting_clip(), [])

        errands._blocking_proof(1, "")
        settled_seconds_ago(errands.PROOF_GIVE_UP + 60)
        check("and it gives up eventually", errands._blocking_awaiting_clip(), [])

    print("\nthe receipt waits for the clip")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "the pill", "Alex")
        errands._blocking_claim(("Grandpa",))
        errands._blocking_settle(1, "delivered")
        # The bug this guards: the receipt is the only notification, so
        # sending it before the clip exists means the video never arrives.
        check("not reported while the clip is still being cut", errands.take_report(), [])
        errands._blocking_proof(1, "/tmp/reaction.mp4")
        check("reported as soon as the clip lands", len(errands.take_report()), 1)

    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "the pill", "Alex")
        errands._blocking_claim(("Grandpa",))
        errands._blocking_settle(1, "delivered")
        import sqlite3

        stale = _iso(datetime.now() - timedelta(seconds=600))
        with sqlite3.connect(errands.DB) as db:
            db.execute("UPDATE errands SET settled_at = ?", (stale,))
        check(
            "but it is not held hostage by a clip that never comes",
            len(errands.take_report()),
            1,
        )

    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        errands.queue("Nonno", "the pill", "Alex", hours=0.1)
        import sqlite3

        with sqlite3.connect(errands.DB) as db:
            db.execute("UPDATE errands SET expires_at = ?", (_iso(datetime.now()),))
        errands.expire_now()
        check("an expired errand is reported at once, it has no clip", len(errands.take_report()), 1)

    print("\nsaid where it was asked for")

    bedroom = stations.station("bedroom")
    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        claims(
            "an unknown place is refused with the places there are",
            errands.queue("anyone", "hello", at="attic").get("error"),
            "bedroom (Alex's bedroom",
        )
        sent = errands.queue("someone", "does he need anything from the shop?", "Alex", kind="ask", at="bedroom")
        check("'someone' is whoever is there", sent["for"], "whoever is in Alex's bedroom")
        check("said through the bedroom phone", sent["device"], bedroom.device)
        check("without waiting for a camera there is none of", sent["waits_for_camera"], False)
        check("the kitchen never takes it, whoever it sees",
              errands._blocking_claim(("Grandpa",), True), None)
        check("the bedroom takes it at once", errands._blocking_claim_at("bedroom")["id"], sent["id"])

        kitchen = errands.queue("Nonno", "lunch is in the fridge", "Alex")
        check("and the bedroom never takes the kitchen's",
              errands._blocking_claim_at("bedroom"), None)
        errands._blocking_claim(("Grandpa",))
        check("a bedroom session restarting requeues only its own",
              errands._blocking_revive(("bedroom",)), 1)
        check("leaving the kitchen's mid-delivery alone",
              next(e["state"] for e in errands.recent() if e["id"] == kitchen["id"]), "delivering")
        check("a named person needs no enrolled face where there is no camera",
              errands.queue("Alex", "call the bank", at="bedroom").get("ok"), True)
        claims("but has to be somebody",
               errands.queue("the postman", "hello", at="bedroom").get("error"), "Nobody called")

    with tempfile.TemporaryDirectory() as box:
        fresh(Path(box))
        said: list[str] = []

        async def speak(instruction, listen=None, remember=None):
            said.append(instruction)

        async def sweep(at, labels=()):
            watcher = errands.Errands(presence=FakePresence(labels), speak=speak, busy=lambda: False, station=at)
            await watcher._deliver()

        ask = errands.queue("dad", "does he need anything from the shop?", "Alex", kind="ask", at="bedroom")
        asyncio.run(sweep(stations.KITCHEN, ["Grandpa"]))
        check("Nonno in the kitchen does not get the bedroom's question", said, [])
        asyncio.run(sweep(bedroom))
        check("the bedroom asks it with nobody seen", len(said), 1)
        claims("addressing him by name", said[0], "begin by addressing Nonno by name")
        claims("knowing what it speaks through", said[0], "an old Android phone on the bedside table in Alex's bedroom")
        claims("in his language", said[0], "Speak Italian")
        check("and not claiming he is in the kitchen", "in the kitchen" in said[0], False)
        check("no camera, so no clip to wait for", errands._blocking_awaiting_clip(), [])
        receipt = errands.take_report()
        check("so the receipt goes at once", [r["id"] for r in receipt], [ask["id"]])
        check("and says where", errands.place(receipt[0]).label, "Alex's bedroom")

        later = errands.queue("anyone", "dinner at eight", "Alex", at="bedroom")
        check("a waiting errand can be withdrawn", errands.cancel(later["id"]).get("ok"), True)
        asyncio.run(sweep(bedroom))
        check("and is then never said", len(said), 1)
        claims("withdrawing it twice says why not", errands.cancel(later["id"]).get("error"), "cancelled")
        check("nor reported back", errands.take_report(), [])

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
