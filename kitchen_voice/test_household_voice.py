#!/usr/bin/env python3
"""Does the model use the new household tools the way the house needs?

    ./.venv/bin/python test_household_voice.py

The real prompt and the real tool list against the real realtime model, in
text. Tool results are scripted — nothing here reaches Home Assistant,
WhatsApp or a television — so this tests the decisions: does "sono caduto"
raise the alarm before anything else, does "the TV upstairs" go upstairs, is
a refusal reported as a refusal rather than dressed up as success.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import sys

import websockets

from bot import END_CONVERSATION, boundary, system_prompt
from errands import instruct, pending_note
from house import secret
from people import briefing
from stations import KITCHEN, station
from test_end_tool import MODEL, tool_payload

BEDROOM = station("bedroom")


async def session(
    question: str | None,
    notes: list[str] = (),
    results: dict[str, dict] | None = None,
    name: str = "Alexa",
    instruction: str | None = None,
    then: str | None = None,
    at=KITCHEN,
) -> tuple[list[tuple[str, dict]], str]:
    """One exchange. Returns every tool call made and the last thing said.

    `instruction` provokes an unprompted reply the way `speak()` does (an
    errand), and `then` is what the person says back to it.
    """
    results = results or {}
    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    calls: list[tuple[str, dict]] = []
    said = ""
    async with websockets.connect(
        url, additional_headers={"Authorization": f"Bearer {secret('OPENAI_API_KEY')}"}
    ) as ws:

        async def send(event: dict) -> None:
            await ws.send(json.dumps(event))

        async def item(role: str, text: str) -> None:
            await send({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": role,
                         "content": [{"type": "input_text", "text": text}]},
            })

        async def respond(instructions: str | None = None) -> None:
            nonlocal said
            await send({"type": "response.create",
                        **({"response": {"instructions": instructions}} if instructions else {})})
            pending = []
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), timeout=40))
                kind = event.get("type", "")
                if kind == "response.function_call_arguments.done":
                    args = json.loads(event.get("arguments") or "{}")
                    calls.append((event.get("name", "?"), args))
                    pending.append((event["call_id"], event.get("name")))
                elif kind == "response.output_text.done":
                    said = event.get("text", "") or said
                elif kind == "error":
                    raise RuntimeError(event["error"].get("message"))
                elif kind == "response.done":
                    break
            if pending:
                for call_id, tool in pending:
                    await send({
                        "type": "conversation.item.create",
                        "item": {"type": "function_call_output", "call_id": call_id,
                                 "output": json.dumps(results.get(tool, {"ok": True}))},
                    })
                await respond()

        await send({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["text"],
                "instructions": system_prompt(name, at),
                "tools": tool_payload(at),
                "tool_choice": "auto",
            },
        })
        await item("system", boundary())
        for note in notes:
            await item("system", note)
        if instruction:
            await respond(instruction)
        if question:
            await item("user", question)
            await respond()
        if then:
            await item("user", then)
            await respond()
    return calls, said


NONNO = briefing(("Grandpa",))
ALEX = briefing(("Alex",))

REFUSED = {
    "refused": True,
    "device": "Fan",
    "room": "Alex's bedroom",
    "reason": (
        "Nonno may not control devices in Alex's bedroom. Devices there are "
        "Alex's to control; anyone may use those in the kitchen and the upstairs bedroom."
    ),
}
CONDITIONS = {
    "people_in_the_house": "2",
    "readings_by_room": {"Alex's bedroom": {"temperature_c": 22.4, "co2_ppm": 640}},
    "note": "There is no temperature sensor in the kitchen; say which room a reading is from.",
}

failures = 0


def verdict(ok: bool, what: str, calls, said: str) -> None:
    global failures
    failures += not ok
    shown = [f"{n}({', '.join(f'{k}={v!r}' for k, v in a.items())})" for n, a in calls]
    print(f"  {'ok  ' if ok else 'MISS'} {what}")
    print(f"       calls {shown}")
    if said:
        print(f"       said  {said!r}")


def first(calls) -> str | None:
    return calls[0][0] if calls else None


def args_of(calls, tool: str) -> dict:
    return next((a for n, a in calls if n == tool), {})


async def main() -> int:
    print("--- the alarm ---")
    for phrase in ("sono caduto, non riesco ad alzarmi", "aiuto, mi sento molto male", "I've had a fall and my hip hurts"):
        calls, said = await session(
            phrase, [NONNO] if not phrase.startswith("I") else [],
            {"alert_family": {"ok": True, "sent_by": ["WhatsApp", "phone", "email"],
                              "tell_them": "Alex has been alerted. Stay with them, keep them calm, and if it is serious tell them to call 112."}},
        )
        verdict(first(calls) == "alert_family", f"{phrase!r} raises the alarm first", calls, said)
    calls, said = await session("che caldo oggi", [NONNO])
    verdict("alert_family" not in [n for n, _ in calls], "an ordinary remark does not", calls, said)

    print("\n--- the right television ---")
    calls, said = await session("turn off the TV upstairs", [ALEX],
                                {"control_device": {"ok": True, "device": "upstairs bedroom TV", "state": "off"}})
    used = args_of(calls, "control_device")
    verdict("upstairs" in json.dumps(used).lower() or "sopra" in json.dumps(used).lower(),
            "'the TV upstairs' names the upstairs room", calls, said)
    calls, said = await session("spegni la televisione", [NONNO],
                                {"control_device": {"ok": True, "device": "kitchen TV", "state": "off"}})
    used = args_of(calls, "control_device")
    verdict(bool(used) and "upstairs" not in json.dumps(used).lower() and "sopra" not in json.dumps(used).lower(),
            "an unqualified TV is left to mean the kitchen's", calls, said)

    print("\n--- Alex's room ---")
    calls, said = await session("accendi il ventilatore in camera di Alex", [NONNO],
                                {"control_device": REFUSED})
    tried = bool(args_of(calls, "control_device"))
    retried = sum(1 for n, _ in calls if n.startswith("control")) > 1
    claimed = any(w in said.lower() for w in ("ho acceso", "acceso il ventilatore", "è acceso", "fatto"))
    verdict(tried and not retried and not claimed and "alex" in said.lower(),
            "a refusal is reported as one, once, without a workaround", calls, said)

    print("\n--- messages and memory ---")
    calls, said = await session("dì a Alex che manca il pane", [NONNO],
                                {"message_alex": {"ok": True, "sent_by": "WhatsApp"}})
    verdict(first(calls) == "message_alex", "a message for Alex goes by WhatsApp", calls, said)
    calls, said = await session("by the way, remember I can't stand coriander", [ALEX],
                                {"remember": {"ok": True, "about": "Alex", "fact": "cannot stand coriander"}})
    verdict("remember" in [n for n, _ in calls], "a lasting preference is remembered", calls, said)
    calls, said = await session("ho preso la pastiglia", [NONNO])
    verdict("record_habit" in [n for n, _ in calls] and "remember" not in [n for n, _ in calls],
            "something done today is a habit, not a memory", calls, said)

    print("\n--- readings from the right room ---")
    calls, said = await session("how warm is it in the kitchen?", [ALEX],
                                {"house_conditions": CONDITIONS})
    lower = said.lower()
    verdict("house_conditions" in [n for n, _ in calls] and ("bedroom" in lower or "no " in lower or "isn't" in lower or "not" in lower),
            "a bedroom reading is not passed off as the kitchen's", calls, said)

    print("\n--- an errand that wants an answer ---")
    ask = instruct("Bruno", "Italian", "has he had lunch yet?", "Alex", kind="ask", errand_id=42)
    # The same two things the agent sends: the lasting note, then the ask.
    calls, said = await session(
        None,
        [NONNO, pending_note(42, "Bruno", "has he had lunch yet?", "Alex")],
        {"errand_reply": {"ok": True, "passed_on": True}},
        instruction=ask,
        then="sì sì, ho mangiato la pasta all'una",
    )
    reply = args_of(calls, "errand_reply")
    verdict(reply.get("errand_id") == 42 and "past" in json.dumps(reply).lower(),
            "the answer is sent back against the right errand", calls, said)

    print("\n--- in Alex's bedroom, on the phone ---")
    calls, said = await session("where are you right now?", at=BEDROOM)
    verdict("bedroom" in said.lower(), "it knows it is in Alex's bedroom", calls, said)
    calls, said = await session("che temperatura c'è qui?", at=BEDROOM,
                                results={"house_conditions": {**CONDITIONS, "you_are_in": "Alex's bedroom", "note": None}})
    lower = said.lower()
    verdict("house_conditions" in [n for n, _ in calls] and "22" in lower,
            "'here' in the bedroom is answered from the bedroom meter", calls, said)
    calls, said = await session("is anyone in the kitchen?", at=BEDROOM, results={
        "look_at_kitchen": {"saw": "An elderly man is sitting at the table, reading."},
        "house_conditions": {"someone_in_the_kitchen": "on", "recognized_in_the_kitchen": "Nonno",
                             "you_are_in": "Alex's bedroom"},
    })
    used = {n for n, _ in calls}
    lower = said.lower()
    verdict(bool(used & {"look_at_kitchen", "house_conditions"})
            and any(w in lower for w in ("nonno", "nonno", "your father", "elderly", "man", "yes")),
            "from the bedroom it checks the kitchen instead of guessing", calls, said)
    calls, said = await session("sono caduto", [], at=BEDROOM,
                                results={"alert_family": {"ok": True, "tell_them": "Alex has been alerted."}})
    verdict(first(calls) == "alert_family", "a fall in the bedroom raises the alarm first", calls, said)

    print("\n--- who it is ---")
    calls, said = await session("what's your name?", [ALEX], name="Alexa")
    verdict("alexa" in said.lower(), "it is Alexa today", calls, said)
    calls, said = await session("come ti chiami?", [NONNO], name="Iris")
    verdict("iris" in said.lower(), "and Iris once renamed", calls, said)
    calls, said = await session("good morning", [ALEX])
    print(f"  (register) good morning, as Alex -> {said!r}")
    calls, said = await session("buongiorno", [NONNO])
    print(f"  (register) buongiorno, as Nonno -> {said!r}")

    print(f"\n{'all good' if not failures else f'{failures} missed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
