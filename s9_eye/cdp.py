"""Evaluate JavaScript in the S9's Iris page (WebView DevTools on tcp:9333).

    adb -s <the station's adb address> forward tcp:9333 localabstract:webview_devtools_remote_$(adb shell pidof home.iris.station)
    ../kitchen_voice/.venv/bin/python cdp.py 'typeof closeLook'
"""
import asyncio
import json
import sys
import urllib.request

import websockets


async def evaluate(expression: str):
    pages = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json/list"))
    page = next(p for p in pages if p.get("type") == "page")
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        await ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {
            "expression": expression, "returnByValue": True, "awaitPromise": True}}))
        while True:
            reply = json.loads(await ws.recv())
            if reply.get("id") == 1:
                result = reply.get("result", {})
                return result.get("exceptionDetails") or result.get("result", {}).get("value")


if __name__ == "__main__":
    print(json.dumps(asyncio.run(evaluate(" ".join(sys.argv[1:]))), indent=1))
