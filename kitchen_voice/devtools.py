#!/usr/bin/env python3
"""Evaluate JavaScript in the Echo Show's browser, from here.

Opera is Chromium, so it exposes a DevTools socket over ADB. Without this the
only window into the device's page is a screenshot, which cannot tell a stale
cached copy from a layout bug.

    adb -s <the kitchen station's adb address> forward tcp:9222 localabstract:com.opera.browser.devtools
    ./.venv/bin/python devtools.py 'innerHeight'
"""

from __future__ import annotations

import asyncio
import json
import sys
import urllib.request

import websockets


async def evaluate(expression: str) -> None:
    pages = json.load(urllib.request.urlopen("http://127.0.0.1:9222/json/list"))
    page = next((p for p in pages if p.get("type") == "page"), None)
    if not page:
        raise SystemExit("no page found; is the browser open and forwarded?")

    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        await ws.send(json.dumps({
            "id": 1,
            "method": "Runtime.evaluate",
            "params": {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
        }))
        while True:
            reply = json.loads(await ws.recv())
            if reply.get("id") != 1:
                continue  # skip unsolicited events
            result = reply.get("result", {})
            if "exceptionDetails" in result:
                print(json.dumps(result["exceptionDetails"], indent=2))
            else:
                print(json.dumps(result.get("result", {}).get("value"), indent=2))
            return


if __name__ == "__main__":
    asyncio.run(evaluate(" ".join(sys.argv[1:]) or "location.href"))
