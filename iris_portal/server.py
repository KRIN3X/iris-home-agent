#!/usr/bin/env python3
"""Iris portal: the house agent's terminal.

    ~/homelab/kitchen_voice/.venv/bin/python server.py            # LAN interface, :8130
    ~/homelab/kitchen_voice/.venv/bin/python server.py --host 127.0.0.1

Runs in kitchen_voice's virtualenv because it imports the agent's own
modules (prompt, tools, stores); it never talks to the live voice process.

Gated like housemap: bound to the physical LAN interface only, and every
request's socket address must be on that subnet, loopback or the tailnet
(which reaches the LAN address through the Tailscale subnet route). The portal can
act as its operator (Alex by default) when actions are on, so this
gate is what keeps it inside the house.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kitchen_voice"))

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from loguru import logger  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import settings as store  # noqa: E402
import agent  # noqa: E402
import cameras  # noqa: E402
import data  # noqa: E402
import household  # noqa: E402
import toolbox  # noqa: E402
import conversations  # noqa: E402
import speaker  # noqa: E402
import voice_review  # noqa: E402

STATIC = HERE / "static"


def lan_interface() -> tuple[str, str]:
    skip = ("lo", "docker", "br-", "veth", "tailscale", "wg", "tun", "virbr")
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        out = ""
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[1].startswith(skip):
            continue
        try:
            iface = ipaddress.ip_interface(parts[3])
        except ValueError:
            continue
        if iface.ip.is_private:
            return str(iface.ip), str(iface.network)
    return "127.0.0.1", "127.0.0.0/8"


LAN_ADDRESS, LAN_NETWORK = lan_interface()
# The tailnet too: tailnet devices reach the LAN address through this host's
# Tailscale subnet route and arrive with their own 100.x address, not NATed.
# tailscaled drops that range on any interface other than tailscale0.
TAILNET = "100.64.0.0/10"
ALLOWED = [ipaddress.ip_network(LAN_NETWORK), ipaddress.ip_network("127.0.0.0/8"),
           ipaddress.ip_network(TAILNET)]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # The journal scan is the slow part of the first history load.
    warm = asyncio.create_task(asyncio.to_thread(data._journal, store.load()["history_days"]))
    recording = asyncio.create_task(cameras.keep_recording_as_set())
    yield
    warm.cancel()
    recording.cancel()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def gate(request: Request, call_next):
    try:
        peer = ipaddress.ip_address(request.client.host if request.client else "0.0.0.0")
    except ValueError:
        peer = None
    if peer is None or not any(peer in net for net in ALLOWED):
        return JSONResponse({"error": "LAN only"}, status_code=403)
    return await call_next(request)


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/settings")
async def get_settings():
    return {"settings": store.load(), "choices": store.choices(), "defaults": store.DEFAULTS}


@app.put("/api/settings")
async def put_settings(request: Request):
    changes = await request.json()
    if not isinstance(changes, dict):
        raise HTTPException(400, "An object, please.")
    saved = store.save(changes)
    logger.info(f"settings saved: {sorted(changes)}")
    return {"settings": saved}


@app.get("/api/voice-sample/{name}")
async def voice_sample(name: str):
    path = store.VOICE_SAMPLES / f"{name}.wav"
    if name not in store.GEMINI_VOICES or not path.is_file():
        raise HTTPException(404, "No sample of that voice.")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/status")
async def status():
    return await data.status(store.load())


@app.get("/api/pipeline")
async def pipeline():
    return await data.pipeline(store.load())


@app.get("/api/topology")
async def topology():
    return await data.topology()


@app.get("/api/cameras")
async def camera_list():
    return {"cameras": await cameras.listing(), "limit": cameras.VIEW_LIMIT}


class Recording(BaseModel):
    on: bool


@app.put("/api/cameras/{cid}/recording")
async def camera_recording(cid: str, body: Recording):
    if cid not in cameras.RECORDED:
        raise HTTPException(404, "That camera has no recording switch.")
    try:
        now = await cameras.set_recording(cid, body.on)
    except Exception as err:  # noqa: BLE001
        raise HTTPException(502, f"Could not reach Frigate's switch: {err}") from err
    if now is None:
        raise HTTPException(502, "Frigate did not answer.")
    return {"recording": now}


@app.get("/api/cameras/{cid}/live")
async def camera_live(cid: str):
    """One camera as MJPEG for an <img>, read only while the tile is open."""
    urls = await asyncio.to_thread(cameras.sources, cid)
    if not urls:
        raise HTTPException(404, "No such camera.")
    if cameras.busy():
        raise HTTPException(429, "Too many views open.")
    return StreamingResponse(
        cameras.frames(cid, urls), media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.get("/api/history")
async def history():
    return {"groups": await asyncio.to_thread(data.history, store.load())}


@app.get("/api/conversation/{cid:path}")
async def conversation(cid: str):
    found = await asyncio.to_thread(data.conversation, cid, store.load())
    if not found:
        raise HTTPException(404, "No such conversation.")
    return found


class Prompt(BaseModel):
    text: str
    session: int | None = None


@app.post("/api/prompt")
async def prompt(body: Prompt):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Say something.")
    if len(text) > 4000:
        raise HTTPException(413, "Too long.")
    settings = store.load()

    async def stream():
        try:
            async for event in agent.run(body.session, text, settings):
                yield json.dumps(event, ensure_ascii=False, default=str) + "\n"
        except Exception as err:  # noqa: BLE001
            logger.exception("prompt failed")
            yield json.dumps({"t": "error", "text": f"The portal failed: {err}"}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/events")
async def events(request: Request):
    queue = agent.bus.subscribe()

    async def stream():
        try:
            yield ": hello\n\n"
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20)
                    yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            agent.bus.unsubscribe(queue)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# -- what Iris knows: people, standing rules, memory ---------------------------


@app.exception_handler(household.Refused)
async def refused(_request: Request, err: household.Refused):
    return JSONResponse({"error": str(err), **err.extra}, status_code=err.status)


async def _as_operator(fn, *args):
    return await asyncio.to_thread(fn, store.load()["operator"], *args)


@app.get("/api/tools")
async def get_tools():
    s = store.load()
    found = await asyncio.to_thread(toolbox.catalogue, s["operator"], s["room"])
    return {**found, "actions": bool(s["actions"])}


@app.get("/api/people")
async def get_people():
    return await _as_operator(household.people_view)


@app.post("/api/people")
async def post_person(request: Request):
    body = await request.json()
    return await _as_operator(household.save_person, body.get("label", ""), body.get("form") or {},
                              body.get("version"), bool(body.get("new")))


@app.delete("/api/people")
async def delete_person(label: str, version: str | None = None):
    return await _as_operator(household.delete_person, label, version)


@app.get("/api/people/raw")
async def get_people_raw():
    return await _as_operator(household.raw_people)


@app.put("/api/people/raw")
async def put_people_raw(request: Request):
    body = await request.json()
    return await _as_operator(household.save_raw_people, str(body.get("text") or ""), body.get("version"))


@app.post("/api/people/routine")
async def switch_routine(request: Request):
    body = await request.json()
    return await _as_operator(household.switch_routine, str(body.get("label") or ""), str(body.get("what") or ""),
                              body.get("off") is True, bool(body.get("spoken")), body.get("version"))


@app.delete("/api/people/routine")
async def delete_spoken_routine(label: str, what: str):
    return await _as_operator(household.drop_spoken_routine, label, what)


@app.get("/api/rules")
async def get_rules():
    return await _as_operator(household.rules_view)


@app.post("/api/rules")
async def post_rule(request: Request):
    body = await request.json()
    return await _as_operator(household.add_rule, str(body.get("rule") or ""), str(body.get("station") or ""))


@app.put("/api/rules/{rid}")
async def put_rule(rid: int, request: Request):
    body = await request.json()
    return await _as_operator(household.update_rule, rid, str(body.get("rule") or ""), str(body.get("station") or ""))


@app.delete("/api/rules/{rid}")
async def delete_rule(rid: int):
    return await _as_operator(household.delete_rule, rid)


@app.get("/api/memory")
async def get_memory():
    return await _as_operator(household.memory_view)


@app.post("/api/memory")
async def post_fact(request: Request):
    body = await request.json()
    return await _as_operator(household.add_fact, str(body.get("person") or ""), str(body.get("fact") or ""),
                              bool(body.get("private")))


@app.put("/api/memory/{fid}")
async def put_fact(fid: int, request: Request):
    body = await request.json()
    return await _as_operator(household.update_fact, fid, str(body.get("person") or ""), str(body.get("fact") or ""),
                              bool(body.get("private")))


@app.delete("/api/memory/{fid}")
async def delete_fact(fid: int):
    return await _as_operator(household.delete_fact, fid)


# -- voice review: listening back to the kitchen, labelling in bulk ------------


def _voices(operator: str, days: int, show: str) -> dict:
    return {
        "items": voice_review.items(days, show),
        "counts": voice_review.counts(days),
        # A fresh read: the kitchen adds profiles, and this process would
        # otherwise hold on to the first set it saw.
        "people": voice_review.choices(speaker.VoicePrints()),
        "not_a_person": voice_review.NOT_A_PERSON,
        "can_edit": household.can_edit(operator),
        "owner": household.owner(),
        "audio_days": conversations.AUDIO_DAYS,
        "apply_every": int(voice_review.APPLY_EVERY),
    }


@app.get("/api/voices")
async def get_voices(days: int = 7, show: str = "unlabelled"):
    if show not in ("unlabelled", "labelled", "all"):
        raise HTTPException(400, "show: unlabelled, labelled or all.")
    return await _as_operator(_voices, max(1, min(days, 30)), show)


@app.get("/api/voices/{line}.wav")
async def voice_audio(line: int):
    data = await asyncio.to_thread(voice_review.wav, line)
    if data is None:
        raise HTTPException(404, "No audio for that line (it goes after a week).")
    return Response(data, media_type="audio/wav", headers={"Cache-Control": "private, max-age=3600"})


def _label(operator: str, lines: list, label: str | None) -> dict:
    if not household.can_edit(operator):
        raise household.Refused(
            f"Only {household.owner()} can say who spoke; the portal is typing as {operator}.", 403)
    if not isinstance(lines, list) or not all(isinstance(i, int) for i in lines) or len(lines) > 1000:
        raise household.Refused("lines: a list of line ids, please.")
    try:
        return voice_review.label(lines, label)
    except ValueError as err:
        raise household.Refused(str(err)) from err


@app.post("/api/voices/label")
async def label_voices(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "An object, please.")
    label = body.get("label")
    return await _as_operator(_label, body.get("lines"), label if isinstance(label, str) else None)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main() -> int:
    parser = argparse.ArgumentParser(description="Iris portal")
    parser.add_argument("--host", default=None, help=f"bind address (default: LAN interface, now {LAN_ADDRESS})")
    parser.add_argument("--port", type=int, default=8130)
    args = parser.parse_args()
    host = args.host or LAN_ADDRESS
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    if not args.host and LAN_ADDRESS == "127.0.0.1":
        # Started before DHCP. Binding loopback would succeed and stick, so
        # exit and let systemd's Restart= try again once the LAN is up.
        logger.error("no LAN address yet, exiting so systemd retries")
        return 1
    logger.info(f"Iris portal on http://{host}:{args.port}/ answering {', '.join(map(str, ALLOWED))}")
    uvicorn.run(app, host=host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
