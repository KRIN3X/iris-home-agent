#!/usr/bin/env python3
"""A reconnect to Gemini must not send the session's old tool results again.

    KITCHEN_VOICE_MODEL=gemini ./.venv/bin/python test_gemini_reconnect.py

On 2026-10-25 at 15:00 the first tool call after one of Gemini's routine
reconnects (look_here, in the bedroom) went back with seven earlier results
alongside it, and Iris answered them all. No network: the service is built
but never connected, and what it would send is recorded instead.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio

os.environ["KITCHEN_VOICE_MODEL"] = "gemini"

import bot  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def call(context: LLMContext, tool_id: str, result: str) -> None:
    context.add_message({"role": "assistant", "tool_calls": [
        {"id": tool_id, "type": "function", "function": {"name": "look_here", "arguments": "{}"}}]})
    context.add_message({"role": "tool", "tool_call_id": tool_id, "content": result})


async def after_reconnect(disconnect) -> list[str]:
    llm = bot.build_llm()
    context = LLMContext()
    call(context, "old1", '{"saw": "an old photo"}')
    call(context, "old2", '{"ok": true}')
    llm._context = context
    await llm._process_completed_function_calls(send_new_results=False)
    sent: list[str] = []

    async def record(tool_call_id, _name, _result) -> None:
        sent.append(tool_call_id)

    llm._tool_result = record
    await disconnect(llm)
    call(context, "new1", '{"saw": "a wire stripper"}')
    llm._session = object()
    await llm._process_completed_function_calls(send_new_results=True)
    return sent


async def main() -> int:
    print("\ntool results across a reconnect")
    base = type(bot.build_llm()).__mro__[1]
    check("Pipecat on its own sends them all again (the bug)",
          await after_reconnect(lambda llm: base._disconnect(llm)), ["old1", "old2", "new1"])
    check("ours sends only the new one", await after_reconnect(lambda llm: llm._disconnect()), ["new1"])
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
