"""End-to-end look_here against the real S9 stream, outside the running Iris.

    cd ~/homelab/kitchen_voice && .venv/bin/python ../s9_eye/e2e_look.py

Runs the real KitchenTools.look_here for the bedroom station (go2rtc's
bedroom_eye, the real vision model), serves server.app on 127.0.0.1:7869 and
reads the page's MJPEG preview from it while the look lasts.
"""
import asyncio
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kitchen_voice"))

import uvicorn  # noqa: E402

import server  # noqa: E402
import stations  # noqa: E402
import tools  # noqa: E402

PORT = 7869
OUT = str(HERE)
started = time.monotonic()
log: list[str] = []


def note(what: str) -> None:
    log.append(f"{time.monotonic() - started:6.2f}s  {what}")


def read_preview(token: str, result: dict) -> None:
    url = f"http://127.0.0.1:{PORT}/api/look/{token}/live"
    parts, first = 0, None
    try:
        with urllib.request.urlopen(url, timeout=30) as reply:
            result["type"] = reply.headers["Content-Type"]
            buf = b""
            while chunk := reply.read(4096):
                buf += chunk
                while (start := buf.find(b"\xff\xd8")) >= 0 and (end := buf.find(b"\xff\xd9", start)) >= 0:
                    jpeg, buf = buf[start:end + 2], buf[end + 2:]
                    parts += 1
                    if first is None:
                        first = time.monotonic() - started
                        open(f"{OUT}/e2e_preview.jpg", "wb").write(jpeg)
    except Exception as err:  # noqa: BLE001
        result["error"] = repr(err)
    result.update(parts=parts, first=first)


async def main() -> None:
    config = uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning")
    web = uvicorn.Server(config)
    threading.Thread(target=web.run, daemon=True).start()
    while not web.started:
        await asyncio.sleep(0.05)

    preview: dict = {}
    readers: list[threading.Thread] = []

    def page(**data) -> None:
        look = data.get("look")
        if not look:
            return
        note(f"page told {dict((k, v) for k, v in look.items() if k != 'token')}")
        if set(look) == {"token"}:
            reader = threading.Thread(target=read_preview, args=(look["token"], preview), daemon=True)
            reader.start()
            readers.append(reader)

    real_eye = tools.ask_eye

    def eye(image, question, *args):
        note(f"photo {len(image)} bytes to the vision model")
        open(f"{OUT}/e2e_still.jpg", "wb").write(image)
        return real_eye(image, question, *args)

    tools.ask_eye = eye
    hands = tools.KitchenTools(
        notify=page, speak=lambda *_a, **_k: asyncio.sleep(0), working=lambda _: None,
        station=stations.station("bedroom"),
    )
    note("look_here called")
    got = await hands.look_here("What do you see?")
    note(f"look_here returned {got}")
    for reader in readers:
        reader.join(5)
    print("\n".join(log))
    print("preview:", preview)
    web.should_exit = True


asyncio.run(main())
