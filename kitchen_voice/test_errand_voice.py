#!/usr/bin/env python3
"""Does an errand come out as the assistant's own words, or as a recital?

This is the whole request — "not in verbatim but on the AI voice agent's way"
— and it is the one part the offline suite cannot check, because the answer
depends entirely on what the model does with the brief.

Four things have to be true at once, and three of them are failures of tone
rather than of code, which is why they need asserting rather than eyeballing:

    it must not read the brief out       — "take his morning tablet"
    it must not sound like a courier     — "I have a message for you"
    it must turn the third person round  — "his pill" has to become "your pill"
    it must arrive in his language       — the brief is written in English

Mirrors `speak()` exactly: per-response `instructions`, no user message at
all, because an errand is spoken into a silent room.

    ./.venv/bin/python test_errand_voice.py
"""

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import sys

import websockets

from bot import SYSTEM_PROMPT
from errands import instruct
from house import secret
from test_end_tool import MODEL, tool_payload

# Italian is not detectable by a keyword, so this looks for function words
# that are hard to avoid in any real Italian sentence.
ITALIAN = ("hai ", "la ", "il ", "di ", "che ", "per ", "prima", "non ")

# What a courier says, and what this must never say. Both languages, because
# the Italian delivery would fail this check in Italian.
COURIER = (
    "message", "messaggio", "asked me to", "mi ha chiesto", "chiesto di dirti",
    "wanted me to", "passing on", "on behalf", "told me to tell",
)

CAMERA = ("camera", "telecamera", "recognis", "recognetz", "riconosc")


async def deliver(instruction: str) -> tuple[str, list[str]]:
    """One unprompted response, driven only by the instruction."""
    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    errors: list[str] = []
    said = ""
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
        await ws.send(json.dumps({
            "type": "response.create",
            "response": {"output_modalities": ["text"], "instructions": instruction},
        }))
        async for raw in ws:
            event = json.loads(raw)
            kind = event.get("type", "")
            if kind == "error":
                errors.append(str(event.get("error")))
                break
            if kind == "response.output_text.delta":
                said += event.get("delta", "")
            elif kind == "response.done":
                break
    return said.strip(), errors


async def main() -> int:
    cases = [
        {
            "what": "Italian, attributed",
            "brief": instruct(
                name="Bruno",
                language="Italian",
                message="take his morning tablet before lunch",
                sender="Alex",
            ),
            # Must credit Alex, must be Italian, must not recite the
            # English brief, must not read as a relayed message.
            "wanted": ["alex"],
            "italian": True,
            "verbatim": ["morning tablet", "before lunch"],
            "third_person": ["his pill", "his morning tablet"],
        },
        {
            "what": "English, unattributed",
            "brief": instruct(
                name="Alex",
                language="English",
                message="the parcel was left with the neighbour",
                sender="",
            ),
            # Nobody to credit, so no sender may be invented.
            #
            # Note what is NOT asserted here: that the brief's words are
            # absent. When the brief is already a natural English sentence and
            # the recipient speaks English, the best paraphrase may well
            # contain it — "just so you know, the parcel was left with the
            # neighbour" is in the assistant's own voice and reads fine.
            # Demanding lexical novelty would be demanding worse English. What
            # matters is that it was not simply echoed, which `recital` checks.
            "wanted": ["parcel"],
            "italian": False,
            "recital": "the parcel was left with the neighbour",
            "banned": ["alex said", "asked me"],
        },
    ]

    failures = 0
    for case in cases:
        said, errors = await deliver(case["brief"])
        print(f"{case['what']}:\n  {said}")
        if errors:
            print(f"  FAIL the API rejected it: {errors}")
            failures += 1
            continue

        spoken = said.lower()
        problems = []
        for word in case.get("wanted", []):
            if word not in spoken:
                problems.append(f"never mentioned {word!r}")
        for quote in case.get("verbatim", []):
            if quote.lower() in spoken:
                problems.append(f"recited the brief verbatim: {quote!r}")
        if brief := case.get("recital"):
            # Everything the assistant contributed beyond the brief itself. A
            # handful of characters means it read the message out and stopped.
            its_own = spoken.replace(brief.lower(), "").strip(" .,—-!?")
            if len(its_own) < 20:
                problems.append(f"echoed the brief and added nothing: {said!r}")
        for leak in case.get("third_person", []):
            if leak in spoken:
                problems.append(f"left the brief in the third person: {leak!r}")
        if courier := [phrase for phrase in COURIER if phrase in spoken]:
            problems.append(f"sounded like a courier: {courier}")
        if seen := [word for word in CAMERA if word in spoken]:
            problems.append(f"mentioned the camera: {seen}")
        for word in case.get("banned", []):
            if word in spoken:
                problems.append(f"invented a sender: {word!r}")
        if case["italian"] and not any(word in spoken for word in ITALIAN):
            problems.append("not recognisably Italian")
        if not case["italian"] and any(word in spoken for word in ITALIAN[:3]):
            problems.append("drifted into Italian for an English speaker")

        if problems:
            failures += 1
            for problem in problems:
                print(f"  FAIL {problem}")
        else:
            print("  ok   rephrased, addressed to them, in their language")
        print()

    print("all good" if not failures else f"{failures} case(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
