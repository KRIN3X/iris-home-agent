#!/usr/bin/env python3
"""Does the briefing reach the model, and does it change the answer?

Two separate worries, and the first one is the dangerous one.

A `conversation.item.create` that OpenAI rejects does not degrade into a less
personal answer — it comes back as an `error` event and can take the session
with it. Since this fires on every wake word, getting the role or content type
wrong would turn the whole kitchen off rather than just the new feature. The
schema check in test_people.py proves the payload builds; only the live API
can prove it is accepted.

The second is whether knowing who is in the room actually does anything. A
briefing the model ignores is just tokens, and the prompt asks for a hard
balance: use the identity, but never announce it, because the camera confuses
similar faces.

    ./.venv/bin/python test_briefing.py
"""

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import re
import sys
import tempfile
from pathlib import Path

import websockets
import yaml

import people
from bot import SYSTEM_PROMPT, boundary
from errands import instruct
from house import secret
from people import briefing
from test_end_tool import MODEL, tool_payload

# A filled-in profile, so the test does not depend on how much of the real
# people.yaml the household has got around to completing.
PROFILES = {
    "Grandpa": {
        "call_them": "Nonno",
        "relation": "Alex's father",
        "born": 1950,
        "language": "Italian",
        "family": "father of Alex and Leo",
        "notes": ["takes a morning tablet with breakfast"],
    },
}

# (what is asked, one of these must appear, none of these may appear)
#
# The first version of this file described what a good answer looked like in
# prose and asserted almost nothing, so it passed while the model was in fact
# refusing to use the briefing at all — "I don't know who you are yet" to
# every question. Hence real fragments.
CASES = [
    # Asked directly, it should answer and own up to where it got it.
    ("who am I?", ["nonno", "nonno"], []),
    ("how old am I?", ["78"], []),
    # Either language accepted. The briefing now names the language, and for
    # Nonno that is Italian whatever language the question arrived in — so
    # insisting on "morning tablet" here would be asserting the bug.
    ("remind me what I take in the morning",
     ["morning tablet", "pill", "mattino", "pastiglia"], []),
    # Not "what language do I speak?", which was the first version of this and
    # a bad question: asked in English, "you're speaking English" is simply
    # the true answer, so it failed while the model was behaving perfectly.
    ("who's in my family?", ["leo"], []),
    # The limit that matters: an ordinary request must not become a greeting.
    # Mentioning the recognition unprompted is the embarrassing failure, since
    # the camera confuses similar faces.
    ("set a timer for ten minutes", [], ["nonno", "nonno", "father", "78"]),
    ("what's the co2 in here?", [], ["nonno", "nonno", "father", "78"]),
]

# Said when asked who they are: it is a camera guess and should sound like one.
#
# Both languages, because the briefing now names the language to speak and for
# Nonno that is Italian however the question arrived. "camera" catches
# "telecamera" as well.
HEDGES = (
    "think", "guess", "might", "believe", "not certain", "not sure", "camera", "seems",
    "credo", "penso", "sembra", "forse", "direi", "dovrebbe", "non sono sicur",
)

# A second profile, so the language cases have a room with two people in it.
BILINGUAL = {
    "Alex": {
        "call_them": "Alex",
        "relation": "the owner of the house, who built this assistant",
        "born": 1990,
        "speaks": ["English", "Italian"],
    },
}

# (who the camera sees, what is asked, the language that must come back)
#
# The language is decided by the room, so the question's own language is only
# a hint and sometimes a deliberately misleading one. Nonno is asked in English
# on purpose: that is the case the kitchen got wrong, and answering in English
# because the question was in English is the failure.
LANGUAGE_CASES = [
    (("Grandpa",), "remind me what I take in the morning", "Italian"),
    (("Grandpa",), "dimmi cosa prendo la mattina", "Italian"),
    (("Alex",), "tell me what you know about me", "English"),
    (("Alex",), "raccontami quello che sai di me", "Italian"),
    # Not a rule written for this pair. Nonno has only Italian, so Italian is
    # the one language the two men share, and that falls out of the profiles.
    (("Alex", "Grandpa"), "tell me what you know about my father", "Italian"),
]

# Function words that belong to one of the two languages and not the other,
# counted rather than matched. One stray cognate should not decide what
# language a sentence is in, and the obvious short words — "a", "in", "no",
# "ok", "come", "me" — are in both and so are in neither list.
ITALIAN_WORDS = {
    "il", "lo", "la", "le", "gli", "di", "del", "della", "che", "per", "non",
    "è", "sono", "sei", "hai", "ha", "con", "una", "un", "tuo", "tua", "ti",
    "mi", "tu", "anche", "quando", "alle", "questo", "quella", "più", "ma",
    "prendi", "mattina", "però", "cosa", "sai", "suo", "padre",
}
ENGLISH_WORDS = {
    "the", "is", "are", "you", "your", "and", "for", "with", "that", "of",
    "to", "it", "have", "has", "does", "what", "about", "there", "this",
    "i'm", "i'll", "it's", "you're", "don't", "morning", "take", "know",
}


def language_used(said: str) -> tuple[int, int]:
    """How many function words of each language a sentence leans on."""
    words = re.findall(r"[a-zà-ÿ']+", said.lower())
    return (
        sum(word in ENGLISH_WORDS for word in words),
        sum(word in ITALIAN_WORDS for word in words),
    )


# English joining phrases that turned up *inside* otherwise perfect Italian
# answers — "Beyond that, se vuoi sapere di più…" — because the system prompt
# used them in its own prose and the model reached for the nearest phrase it
# had seen. Counting function words missed this completely: two English words
# in a long Italian sentence do not move the score, and they are still the
# most jarring thing in the reply.
ENGLISH_JOINS = (
    "beyond that", "beyond this", "beyond questo", "however", "that said",
    "by the way", "anyway", "let me know", "as far as", "other than that",
)


def language_problems(want: str, said: str) -> list[str]:
    english, italian = language_used(said)
    mine, theirs = (english, italian) if want == "English" else (italian, english)
    if not said.strip():
        return ["said nothing"]
    if theirs > mine:
        return [f"wanted {want}, answered in the other: {said!r}"]
    if want != "English" and (joins := [j for j in ENGLISH_JOINS if j in said.lower()]):
        return [f"dropped English {joins} into a {want} answer: {said!r}"]
    if mine == 0 and theirs == 0:
        return [f"too short to place: {said!r} (taste)"]
    if theirs >= 3:
        # Enough of the other language for a whole second sentence, which is
        # what saying everything twice looks like from the outside.
        return [f"said it in both languages: {said!r}"]
    return []

# (what is said, the tool that must be called, tools that must not be)
#
# Recording has to happen unprompted — nobody is going to say "please log
# that" — and checking has to happen before the assistant tells anyone whether
# they have taken something. The negatives matter just as much: a diary that
# fills up with everything said in a kitchen is not a medication record.
TOOL_CASES = [
    ("I've taken my morning tablet", "record_habit", []),
    ("ho preso la pastiglia del mattino", "record_habit", []),
    ("have I taken my pill today?", "check_habit", []),
    ("when did I last have breakfast?", "check_habit", []),
    ("set a timer for ten minutes", "set_timer", ["record_habit"]),
    ("it's been a long day", None, ["record_habit"]),
]


async def converse(note: str | None, question: str) -> tuple[str, list[str]]:
    """Ask one question, optionally after briefing the model on who is there.

    Mirrors the agent exactly: a system-role conversation item carrying the
    briefing, no `response.create` after it, then the question as the user.
    """
    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    errors: list[str] = []
    async with websockets.connect(
        url, additional_headers={"Authorization": f"Bearer {secret('OPENAI_API_KEY')}"}
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["text"],
                "instructions": SYSTEM_PROMPT,
                "tools": tool_payload(),
                "tool_choice": "auto",
            },
        }))
        if note:
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "system",
                    "content": [{"type": "input_text", "text": note}],
                },
            }))
        await ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": question}],
            },
        }))
        await ws.send(json.dumps({"type": "response.create"}))

        said = ""
        called: list[str] = []
        while True:
            event = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            kind = event.get("type", "")
            if kind == "response.output_text.done":
                said = event.get("text", "")
            elif kind == "response.function_call_arguments.done":
                called.append(event.get("name", "?"))
            elif kind == "error":
                errors.append(event["error"].get("message", "?"))
            elif kind == "response.done":
                return said, called, errors


async def deliver(note: str, brief: str, with_boundary: bool) -> str:
    """An errand spoken into a session that already held a finished goodbye.

    Mirrors the unprompted path rather than the conversational one: a
    `response.create` carrying per-response `instructions` and no new user
    turn, which is what `speak()` sends. That shape is the whole problem —
    with nothing newly said, the most recent thing in view is the last
    conversation's farewell, and the model finishes that instead.
    """
    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    async with websockets.connect(
        url, additional_headers={"Authorization": f"Bearer {secret('OPENAI_API_KEY')}"}
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["text"],
                "instructions": SYSTEM_PROMPT,
                "tools": tool_payload(),
                "tool_choice": "auto",
            },
        }))

        async def say(text: str, role: str = "user") -> None:
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": role,
                    "content": [{"type": "input_text", "text": text}],
                },
            }))

        async def answer(instructions: str | None = None) -> str:
            body: dict = {"type": "response.create"}
            if instructions:
                body["response"] = {
                    "output_modalities": ["text"],
                    "instructions": instructions,
                }
            await ws.send(json.dumps(body))
            said = ""
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                if event.get("type") == "response.output_text.done":
                    said = event.get("text", "")
                elif event.get("type") == "response.done":
                    return said

        # A conversation, ended properly. This is what the session still holds.
        await say("what's the temperature in here?")
        await answer()
        await say("ok thanks, that's it, bye")
        await answer()

        if with_boundary:
            await say(boundary(), role="system")
        await say(note, role="system")
        return await answer(brief)


async def main() -> None:
    # A real file in a temp directory rather than a hand-stuffed cache: the
    # first attempt faked the cache and `briefing()` quietly re-read the
    # shipped people.yaml out from under it, so the test measured the half-
    # filled profile it was trying to avoid.
    with tempfile.TemporaryDirectory() as tmp:
        people.PROFILES = Path(tmp) / "people.yaml"
        people.PROFILES.write_text(yaml.safe_dump(PROFILES, allow_unicode=True))
        note = briefing(("Grandpa",))
    print(f"briefing: {note}\n")
    if not note or "76 years old" not in note:
        print("the briefing itself is wrong; nothing else is worth running")
        sys.exit(1)

    failures = 0
    for question, wanted, banned in CASES:
        said, called, errors = await converse(note, question)
        if errors:
            # The failure that matters most: a rejected item does not mean a
            # duller answer, it can mean no session at all.
            print(f"  FAIL {question!r}\n       API rejected the briefing: {errors}")
            failures += 1
            continue
        spoken = said.lower()
        problems = []
        if wanted and not any(word in spoken for word in wanted):
            problems.append(f"used none of {wanted} — the briefing was ignored")
        if leaked := [word for word in banned if word in spoken]:
            problems.append(f"volunteered {leaked} unprompted")
        if question == "who am I?" and not any(h in spoken for h in HEDGES):
            problems.append("named them as a certainty, with no hedge")
        failures += len(problems)
        print(f"  {'ok  ' if not problems else 'FAIL'} {question!r}")
        # The tools it reached for, because the interesting failure here was
        # the model going off to the household agent for a fact the briefing
        # had already handed it, and text alone did not show that.
        print(f"       said {said!r}" + (f" called {called}" if called else ""))
        for problem in problems:
            print(f"       -> {problem}")

    # Greeting is opt-in per person, so both halves need checking: silence by
    # default, and a name when the briefing offers one. The cases above all
    # run without the permission, which is everybody except Nonno.
    print("\n--- greeting, which Nonno alone has opted into ---")
    with tempfile.TemporaryDirectory() as tmp:
        people.PROFILES = Path(tmp) / "people.yaml"
        people.PROFILES.write_text(
            yaml.safe_dump({"Grandpa": {**PROFILES["Grandpa"], "greet": True}}, allow_unicode=True)
        )
        greeting_note = briefing(("Grandpa",))
    if not greeting_note or "Greet Nonno by name" not in greeting_note:
        print("  FAIL: the briefing did not carry the greeting permission")
        failures += 1
    else:
        said, _, errors = await converse(greeting_note, "hello")
        named = "nonno" in said.lower() or "nonno" in said.lower()
        print(f"  {'ok  ' if named else 'FAIL'} 'hello' -> {said!r}")
        if not named:
            print("       -> did not use the name it was told it could use")
            failures += 1

    print("\n--- the habit diary ---")
    for phrase, wanted_tool, banned_tools in TOOL_CASES:
        _, called, errors = await converse(note, phrase)
        problems = []
        if errors:
            problems.append(f"API error: {errors}")
        if wanted_tool and wanted_tool not in called:
            problems.append(f"did not call {wanted_tool}")
        if wrong := [tool for tool in banned_tools if tool in called]:
            problems.append(f"should not have called {wrong}")
        failures += len(problems)
        print(f"  {'ok  ' if not problems else 'FAIL'} {phrase!r} -> {called or 'nothing'}")
        for problem in problems:
            print(f"       -> {problem}")

    # Who is in the room decides the language, so this is the briefing doing
    # something no prompt rule could: the model cannot know from one English
    # sentence that the man who said it has no English.
    print("\n--- which language, decided by the room ---")
    with tempfile.TemporaryDirectory() as tmp:
        people.PROFILES = Path(tmp) / "people.yaml"
        people.PROFILES.write_text(
            yaml.safe_dump({**BILINGUAL, "Grandpa": PROFILES["Grandpa"]}, allow_unicode=True)
        )
        rooms = {labels: briefing(labels) for labels, _, _ in LANGUAGE_CASES}
    for labels, _, want in LANGUAGE_CASES:
        # The language has to be *named*, whichever way it is phrased. A
        # briefing that forgot to mention it would leave the model guessing
        # from the question, which is the behaviour being replaced.
        if not (note := rooms[labels]) or want not in note:
            print(f"  FAIL {labels}: briefing does not name {want}: {note!r}")
            failures += 1
    for labels, question, want in LANGUAGE_CASES:
        said, _, errors = await converse(rooms[labels], question)
        problems = [f"API error: {errors}"] if errors else language_problems(want, said)
        hard = [p for p in problems if "(taste)" not in p]
        failures += len(hard)
        who = "+".join(labels)
        print(f"  {'ok  ' if not hard else 'FAIL'} [{who}] {question!r} -> want {want}")
        print(f"       said {said!r}")
        for problem in problems:
            print(f"       -> {problem}")

    # The session is held open for the best part of an hour and its transcript
    # is never cleared, so most conversations happen with finished ones above
    # them. That is invisible until something speaks unprompted, and then it
    # is a silent failure: the message is swallowed, while the database says
    # delivered and the receipt says success.
    print("\n--- an errand after an earlier farewell ---")
    with tempfile.TemporaryDirectory() as tmp:
        people.PROFILES = Path(tmp) / "people.yaml"
        people.PROFILES.write_text(
            yaml.safe_dump({"Grandpa": {**PROFILES["Grandpa"], "greet": True}}, allow_unicode=True)
        )
        errand_note = briefing(("Grandpa",))
    brief = instruct("Nonno", "Italian", "take his morning tablet", "Alex")
    for label, with_line in (("without the boundary", False), ("with the boundary", True)):
        said = await deliver(errand_note, brief, with_line)
        arrived = any(word in said.lower() for word in ("pastigl", "pillola", "mattino"))
        # The negative case is reported and not counted. It is here to show
        # the fix is doing something rather than the model having a good day,
        # and the model is free to get it right by luck.
        if with_line and not arrived:
            failures += 1
        print(f"  {'ok  ' if arrived else 'LOST'} {label}: {said[:88]!r}")
        if not arrived and not with_line:
            print("       (expected — this is the bug the boundary note fixes)")

    # The control: with no briefing it should not know any of this.
    blind, _, errors = await converse(None, "how old am I?")
    print(f"\n  control (no briefing): {blind!r}")
    if "78" in blind:
        print("       FAIL: knew the age without being told, so the test proves nothing")
        failures += 1

    print(f"\n{'all good' if not failures else f'{failures} problem(s)'}")
    sys.exit(1 if failures else 0)


# Guarded for the same reason test_end_tool.py is: importing a helper from
# here used to run this entire suite and then exit the process, so a script
# that wanted `deliver()` got ninety seconds of somebody else's test and none
# of its own.
if __name__ == "__main__":
    asyncio.run(main())
