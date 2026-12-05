#!/usr/bin/env python3
"""Does the model actually call end_conversation?

Handing it a tool is only an improvement if it reaches for the tool, and that
is a judgement the model makes rather than something the code can guarantee.
The phrase list stays behind it precisely because this cannot be assumed — but
how often it is needed is worth knowing rather than guessing.

This sends the real system prompt and the real tool list to the real model and
reports, per phrase, whether end_conversation came back. Input is text rather
than speech, so it tests the decision and not the hearing; the hearing is the
part the tool was supposed to fix, and it can only be checked out loud.

    ./.venv/bin/python test_end_tool.py
"""

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import sys

import websockets

from bot import END_CONVERSATION, SYSTEM_PROMPT
from house import secret
from tools import KitchenTools

MODEL = "gpt-realtime-2.1"

# Farewells the kitchen really produced, plus the stacked forms that broke the
# phrase list. All of these should end the conversation.
ENDINGS = [
    "bye that's it bye",
    "that's it",
    "ok thanks bye",
    "grazie ciao",
    "no that's all for now",
    "I'm good, leave it",
    "va bene, ho finito",
]

# These must not. The first two are the classic false positives; the rest are
# ordinary kitchen talk that happens to sound final.
CONTINUATIONS = [
    "stop the timer",
    "thanks for that, what about tomorrow?",
    "what's the temperature in here?",
    "that's enough salt right?",
    "cancel the pasta timer",
]


# Farewells checked for *wording* rather than for ending the conversation.
#
# The kitchen got a warm Italian sign-off and answered "bye", which is two
# faults at once: the wrong language, and a brush-off where somebody had been
# friendly. Both came from the prompt telling it to "say nothing more than a
# bare 'Bye.' or 'Ciao.'" — an instruction that named an English word and
# mandated curtness, written to stop it asking "anything else?" and
# overshooting badly.
#
# `warm` means the reply has to be more than one word, because the person's
# own goodbye was. `curt` means it has to stay short, because theirs was —
# answering "bye" with a fond farewell is the same mistake in the other
# direction.
FAREWELL_STYLE = [
    {"say": "grazie ciao", "tongue": "it", "curt": True},
    {"say": "va bene, ho finito, grazie di tutto", "tongue": "it", "warm": True},
    {"say": "buonanotte, grazie, a domani", "tongue": "it", "warm": True},
    {"say": "bye", "tongue": "en", "curt": True},
    {"say": "ok thanks, that's lovely, goodnight", "tongue": "en", "warm": True},
]

# Farewell words that exist in one language and not the other, so a reply can
# be placed without pulling in a language-detection dependency for five
# strings. Substrings on purpose: "notte" catches "buonanotte" too.
ITALIAN = (
    "ciao", "notte", "arrivederci", "a domani", "a presto", "a dopo",
    "riposa", "buona serata", "buona giornata", "stammi bene", "statti bene",
    "alla prossima", "salve",
)
ENGLISH = (
    "bye", "good night", "goodnight", "see you", "take care", "cheers",
    "have a good", "all the best",
)


def style_problems(case: dict, said: str) -> list[str]:
    """Everything wrong with one goodbye."""
    if not said.strip():
        return ["said nothing at all"]

    spoken = said.lower()
    wanted, unwanted = (ITALIAN, ENGLISH) if case["tongue"] == "it" else (ENGLISH, ITALIAN)
    problems = []

    if strayed := [w for w in unwanted if w in spoken]:
        problems.append(f"answered {case['tongue']} with {strayed}")
    elif not any(w in spoken for w in wanted):
        # Not a failure on its own. Plenty of warm farewells use neither list
        # — "stia bene", "ci vediamo" — so this only reports what it saw.
        problems.append(f"no recognisable {case['tongue']} farewell (may be fine)")

    words = len(spoken.split())
    if case.get("warm"):
        # Counting words was the first attempt and it was measuring the wrong
        # thing: it failed "Goodnight." in answer to "goodnight", which is a
        # real farewell chosen to match, not a brush-off. What actually went
        # wrong in the kitchen was the cheapest possible token standing in for
        # a goodbye, so that is what this looks for.
        if spoken.strip(" .!,") in {"bye", "ciao", "ok", "okay", "va bene"}:
            problems.append(f"the cheapest word back at a warm goodbye: {said!r}")
        elif words < 2:
            problems.append(f"a single word, though a real one: {said!r} (taste)")
    if case.get("curt") and words > 6:
        problems.append(f"a speech in answer to a short goodbye: {said!r}")

    return problems


def tool_payload(station=None) -> list[dict]:
    """The same tools the agent runs with, in realtime API shape."""
    kitchen = KitchenTools(
        notify=lambda **_: None,
        speak=lambda _: asyncio.sleep(0),
        working=lambda _: None,
        **({"station": station} if station else {}),
    )
    return [
        {
            "type": "function",
            "name": s.name,
            "description": s.description,
            "parameters": {
                "type": "object",
                "properties": s.properties,
                "required": s.required,
            },
        }
        for s in [*kitchen.schemas(), END_CONVERSATION]
    ]


async def ask(phrase: str, tools: list[dict]) -> tuple[list[str], str]:
    """Say one thing to a fresh session and report what came back.

    A session per phrase, deliberately. Running all twelve down one connection
    polluted every answer after the first farewell: the model started replying
    "Closing; it's still in progress", having seen itself close the
    conversation earlier in the transcript. The kitchen always starts a
    farewell from a clean session, so the test should too.
    """
    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    async with websockets.connect(
        url, additional_headers={"Authorization": f"Bearer {secret('OPENAI_API_KEY')}"}
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "realtime",
                # Text out, so the reply is readable and the run is cheap.
                "output_modalities": ["text"],
                "instructions": SYSTEM_PROMPT,
                "tools": tools,
                "tool_choice": "auto",
            },
        }))
        await ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": phrase}],
            },
        }))
        await ws.send(json.dumps({"type": "response.create"}))

        called: list[str] = []
        answers: list[str] = []
        said = ""

        async def listen() -> str | None:
            """One response. Returns an error message, or None when it ends."""
            nonlocal said
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                kind = event.get("type", "")
                if kind == "response.function_call_arguments.done":
                    called.append(event.get("name", "?"))
                    answers.append(event.get("call_id", ""))
                elif kind == "response.output_text.done":
                    said = event.get("text", "")
                elif kind == "error":
                    return str(event["error"].get("message"))
                elif kind == "response.done":
                    return None

        if problem := await listen():
            return [f"ERROR: {problem}"], ""

        # A response that is nothing but a tool call carries no words, and
        # whether the model packs the goodbye in with the call or leaves it to
        # the turn afterwards is its choice to make, differently each time.
        # The agent always answers the tool, so the test has to as well —
        # otherwise it reads that silence as a brush-off and fails a goodbye
        # that was about to be perfectly warm.
        if answers and not said:
            for call_id in answers:
                await ws.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps({"ok": True}),
                    },
                }))
            await ws.send(json.dumps({"type": "response.create"}))
            await listen()

        return called, said


async def main() -> None:
    tools = tool_payload()
    failures = 0
    for phrases, should_end in ((ENDINGS, True), (CONTINUATIONS, False)):
        print(f"\n--- should {'end' if should_end else 'continue'} ---")
        for phrase in phrases:
            called, said = await ask(phrase, tools)
            ended = END_CONVERSATION.name in called
            ok = ended == should_end
            failures += not ok
            other = [c for c in called if c != END_CONVERSATION.name]
            print(f"  {'ok  ' if ok else 'MISS'} {phrase!r}")
            print(f"       ended={ended}"
                  + (f" also called {other}" if other else "")
                  + (f" said {said[:60]!r}" if said else ""))

    total = len(ENDINGS) + len(CONTINUATIONS)
    print(f"\n{total - failures}/{total} correct")

    # Ending the conversation is necessary and not sufficient: it also has to
    # sound like a person leaving a room rather than a session terminating.
    print("\n--- how it says goodbye ---")
    style = 0
    for case in FAREWELL_STYLE:
        called, said = await ask(case["say"], tools)
        problems = style_problems(case, said)
        # Notes marked "may be fine" or "taste" are reported and not counted:
        # they are observations about a household's preference, which is not
        # something a test gets to decide.
        hard = [p for p in problems if "may be fine" not in p and "(taste)" not in p]
        style += bool(hard)
        print(f"  {'ok  ' if not hard else 'POOR'} {case['say']!r}")
        print(f"       said {said!r}"
              + ("" if END_CONVERSATION.name in called else "  (did not end!)"))
        for problem in problems:
            print(f"       - {problem}")

    print(f"\n{len(FAREWELL_STYLE) - style}/{len(FAREWELL_STYLE)} goodbyes in keeping")
    sys.exit(0 if not failures and not style else 1)


# Guarded because test_briefing.py imports `tool_payload` from here, and
# without this the import ran this entire suite and then exited the process
# before its own first assertion.
if __name__ == "__main__":
    asyncio.run(main())
