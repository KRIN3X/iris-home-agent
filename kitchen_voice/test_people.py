#!/usr/bin/env python3
"""Does the kitchen know who it is talking to?

Three things are worth testing and one of them is not obvious:

The profile rendering, because every fragment it produces is stated to the
model as fact and then said out loud to the person it describes. A field the
household never filled in must vanish, not become "age: unknown".

The hot reload, because `people.yaml` is a file about a family and will be
corrected far more often than the code; a correction that needs a restart will
not get made.

And the shape of the event that carries it, because a malformed
`conversation.item.create` is rejected by OpenAI in a way that kills the whole
session — which is a much worse outcome than not knowing who is in the room.

    .venv/bin/python test_people.py
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import json
import tempfile
from datetime import date
from pathlib import Path

import yaml

import config
import people

CASES: list[tuple[str, dict, list[str]]] = [
    # (what it is checking, profile, fragments that must appear)
    ("a birth year becomes an age", {"born": date.today().year - 76}, ["76 years old"]),
    (
        "a full birth date becomes an age",
        {"born": date(date.today().year - 40, 1, 2)},
        ["39 years old" if (1, 2) > (date.today().month, date.today().day) else "40 years old"],
    ),
    ("an explicit age still works", {"age": 76}, ["76 years old"]),
    ("relation is kept verbatim", {"relation": "Alex's father"}, ["Alex's father"]),
    ("notes are kept", {"notes": ["takes a pill at breakfast"]}, ["takes a pill at breakfast"]),
    ("a lone note need not be a list", {"notes": "walks with a stick"}, ["walks with a stick"]),
    ("language is rendered as speech", {"language": "Italian"}, ["speaks Italian"]),
    ("a list of languages reads as one fact", {"speaks": ["English", "Italian"]},
     ["speaks English and Italian"]),
    # The file was already being written this way before anything parsed it as
    # a list, which is a fair guess at the syntax and worth honouring.
    ("language accepts a comma-separated list", {"language": "English, Italian"},
     ["speaks English and Italian"]),
]

# (what it is checking, who the camera sees, the language, whether it is fixed)
#
# These are the household's actual rules — English for Alex, Italian for
# Nonno, Italian when both are in the room — but none of them is written down
# as a rule anywhere. They fall out of two profiles saying which languages
# each man has, which is why the last two cases matter most: a pair nobody
# wrote a rule for, and a stranger who speaks neither.
ROOMS: list[tuple[str, dict, str, bool]] = [
    (
        "one person, two languages: their first, and open to change",
        {"Alex": {"speaks": ["English", "Italian"]}},
        "English", False,
    ),
    (
        "one person, one language: theirs, and not open to change",
        {"Grandpa": {"speaks": ["Italian"]}},
        "Italian", True,
    ),
    (
        "two people: the language they share, not the first one's preference",
        {"Alex": {"speaks": ["English", "Italian"]}, "Grandpa": {"speaks": ["Italian"]}},
        "Italian", True,
    ),
    (
        "two people with nothing in common pick nobody, rather than letting "
        "the camera's recognition order decide who gets talked over",
        {"Grandpa": {"speaks": ["Italian"]}, "Zia": {"speaks": ["English"]}},
        "", True,
    ),
    (
        "nobody whose language is known decides nothing",
        {"Marta": {"relation": "a neighbour"}},
        "", False,
    ),
]


def check_room_language() -> list[str]:
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        for index, (why, profiles, tongue, fixed) in enumerate(ROOMS):
            # A fresh filename per case. `load` caches on path, mtime and
            # size, and rewriting one file this fast is exactly the collision
            # that cache was written to survive.
            path = Path(tmp) / f"room{index}.yaml"
            path.write_text(yaml.safe_dump(profiles, allow_unicode=True))
            people.PROFILES = path
            got = people.language_for(tuple(profiles))
            if got != (tongue, fixed):
                bad.append(f"{why}: got {got} not {(tongue, fixed)}")

            # Order should not matter: the camera lists faces in whatever
            # order it happened to recognise them.
            backwards = people.language_for(tuple(reversed(list(profiles))))
            if backwards != got:
                bad.append(f"{why}: reversing the room gave {backwards} not {got}")
    return bad

# Fields that are absent, blank, or commented out must leave no trace at all.
EMPTY: list[tuple[str, dict]] = [
    ("nothing at all", {}),
    ("only a spoken name", {"call_them": "Nonno"}),
    ("blank fields", {"relation": "", "language": None, "notes": []}),
    ("unreadable birth date", {"born": "sometime in the forties"}),
]


def check_profiles() -> list[str]:
    bad = []
    for why, profile, expected in CASES:
        person = people._person("Grandpa", profile)
        rendered = person.describe()
        for fragment in expected:
            if fragment not in rendered:
                bad.append(f"{why}: {fragment!r} missing from {rendered!r}")
    for why, profile in EMPTY:
        person = people._person("Grandpa", profile)
        if person.facts:
            bad.append(f"{why}: invented {person.facts}")
        if person.describe() != (profile.get("call_them") or "Grandpa"):
            bad.append(f"{why}: rendered {person.describe()!r}")
    # The label is Frigate's spelling and must never reach a speaker.
    if people._person("Grandpa", {"call_them": "Nonno"}).call_them != "Nonno":
        bad.append("call_them did not override the Frigate label")
    if people._person("Marta", {}).call_them != "Marta":
        bad.append("a profile without call_them should fall back to the label")
    return bad


def check_presence_parsing() -> list[str]:
    """The helper is a comma-separated set, and it is empty far more often."""
    expected = {
        "": (),
        "unknown": (),
        "unavailable": (),
        "Grandpa": ("Grandpa",),
        "Grandpa,Alex": ("Grandpa", "Alex"),
        " Grandpa , Alex ": ("Grandpa", "Alex"),
        "Grandpa,Grandpa": ("Grandpa",),  # a set, so re-seeing someone is a no-op
        "Grandpa,,": ("Grandpa",),
    }
    return [
        f"parse({state!r}) gave {people.parse(state)} not {want}"
        for state, want in expected.items()
        if people.parse(state) != want
    ]


def check_reload() -> list[str]:
    """An edit must land on the next wake word, and a typo must cost nothing."""
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "people.yaml"
        path.write_text("\"Grandpa\":\n  call_them: Nonno\n  relation: the father\n")
        first = people.load(path)
        if "Grandpa" not in first or "the father" not in first["Grandpa"].describe():
            bad.append(f"first read gave {first}")

        path.write_text("\"Grandpa\":\n  call_them: Nonno\n  relation: the grandfather\n")
        again = people.load(path)
        if "the grandfather" not in again["Grandpa"].describe():
            bad.append(f"an edit was not picked up: {again}")

        # A hand-edited YAML file will eventually be invalid. Losing the whole
        # household over one bad line is the wrong trade.
        path.write_text("\"Grandpa\": [this is not a profile\n")
        survived = people.load(path)
        if "Grandpa" not in survived or "the grandfather" not in survived["Grandpa"].describe():
            bad.append(f"a broken file lost the previous profiles: {survived}")
    return bad


def check_briefing() -> list[str]:
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "people.yaml"
        path.write_text(
            "\"Grandpa\":\n  call_them: Nonno\n  relation: Alex's father\n  born: 1950\n"
            "Alex:\n  call_them: Alex\n  relation: the owner\n"
        )
        people.PROFILES = path
        people.load(path)

        if people.briefing(()) is not None:
            bad.append("an empty kitchen should brief nothing")
        if people.briefing(("Rosa",)) is not None:
            bad.append("an unknown face should brief nothing, not a bare label")

        one = people.briefing(("Grandpa",)) or ""
        for fragment in ("Nonno", "Alex's father", "years old", "likely rather than certain"):
            if fragment not in one:
                bad.append(f"briefing is missing {fragment!r}: {one!r}")
        if "Grandpa" in one:
            bad.append(f"Frigate's spelling leaked into the briefing: {one!r}")

        both = people.briefing(("Grandpa", "Alex")) or ""
        if "Nonno" not in both or "Alex" not in both:
            bad.append(f"two people in the room, briefing says {both!r}")

        # Mixed known and unknown: describe who is known, stay quiet about the rest.
        mixed = people.briefing(("Rosa", "Grandpa")) or ""
        if "Nonno" not in mixed or "Rosa" in mixed:
            bad.append(f"mixed recognition briefed as {mixed!r}")

        spoken = people.spoken_names("Grandpa,Rosa")
        if spoken != ["Nonno", "Rosa"]:
            bad.append(f"spoken_names gave {spoken}, expected ['Nonno', 'Rosa']")
    return bad


def check_event_shape() -> list[str]:
    """The payload has to be one OpenAI will accept, not merely one that builds.

    A rejected `conversation.item.create` does not degrade gracefully — it
    takes the session down — so the role and content type are pinned here
    rather than discovered in the kitchen.
    """
    from pipecat.services.openai.realtime import events

    event = events.ConversationItemCreateEvent(
        item=events.ConversationItem(
            type="message",
            role="system",
            content=[events.ItemContent(type="input_text", text="[kitchen camera] Nonno.")],
        )
    )
    payload = json.loads(json.dumps(event.model_dump(exclude_none=True)))
    bad = []
    if payload.get("type") != "conversation.item.create":
        bad.append(f"wrong event type: {payload.get('type')}")
    item = payload.get("item", {})
    if item.get("role") != "system" or item.get("type") != "message":
        bad.append(f"wrong item: {item}")
    content = (item.get("content") or [{}])[0]
    if content.get("type") != "input_text" or "Nonno" not in content.get("text", ""):
        bad.append(f"wrong content: {content}")
    # No response is requested, so the model must not start talking.
    if "response" in payload:
        bad.append("the briefing should not provoke a reply")
    return bad


def check_real_file() -> list[str]:
    """The household's file must load, and must know the father."""
    shipped = config.file("people.yaml")
    loaded = people.load(shipped)
    bad = []
    if "Grandpa" not in loaded:
        bad.append(f"people.yaml does not describe Grandpa: {list(loaded)}")
    elif loaded["Grandpa"].call_them == "Grandpa":
        bad.append("people.yaml still says the Frigate label out loud")
    return bad


def check_household() -> list[str]:
    """The three outcomes the household actually asked for, on the real file.

    `check_room_language` proves the rule; this proves the file is filled in
    to match it. They fail for unrelated reasons: that one breaks when the
    logic is wrong, this one when somebody edits `people.yaml` and drops a
    `speaks:` line, which would silently return the kitchen to guessing.
    """
    people.PROFILES = config.file("people.yaml")
    people.load(people.PROFILES)
    bad = []
    for why, labels, want in [
        ("Alex alone gets English", ("Alex",), ("English", False)),
        ("Nonno alone gets Italian, fixed", ("Grandpa",), ("Italian", True)),
        ("both of them get Italian", ("Alex", "Grandpa"), ("Italian", True)),
    ]:
        if (got := people.language_for(labels)) != want:
            bad.append(f"{why}: got {got} not {want}")
    # The briefing is the only route any of this takes to the model, so a
    # correct decision that never gets stated is still a silent failure.
    note = people.briefing(("Alex", "Grandpa")) or ""
    if "Speak Italian" not in note:
        bad.append(f"the briefing does not name the language: {note!r}")
    return bad


if __name__ == "__main__":
    failures = 0
    for name, check in [
        ("profiles", check_profiles),
        ("presence parsing", check_presence_parsing),
        ("hot reload", check_reload),
        ("briefing", check_briefing),
        ("which language the room gets", check_room_language),
        ("event shape", check_event_shape),
        ("shipped people.yaml", check_real_file),
        ("the household's own rules", check_household),
    ]:
        problems = check()
        failures += len(problems)
        print(f"{name}: {'PASS' if not problems else 'FAIL'}")
        for problem in problems:
            print(f"  - {problem}")
    print("\nall good" if not failures else f"\n{failures} problem(s)")
    raise SystemExit(1 if failures else 0)
