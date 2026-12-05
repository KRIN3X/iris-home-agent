#!/usr/bin/env python3
"""HTTP front door for the kitchen voice agent.

Replaces `pipecat.runner.run.main()`, which exists for development: it mounts
the Pipecat Playground at /client and proxies sessions to imitate Pipecat
Cloud. The kitchen display needs neither, and the Playground's waveform
visualiser is what starved Chromium's audio thread on this 1 GB device until
the microphone track died mid-conversation.

So this serves exactly four things: the page, the WebRTC offer endpoint, an
ICE candidate patch endpoint for clients that trickle, and the camera preview
the page shows while `look_here` takes its photo (snapshots.py). One bot
pipeline is started per peer connection.

    ./.venv/bin/python server.py --host 0.0.0.0 --port 7860

bot.py still has its own __main__ for the Playground, which remains the easier
place to debug a pipeline change.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import asynccontextmanager

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from loguru import logger

from pipecat.runner.types import SmallWebRTCRunnerArguments
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

import bot
import devices
import roles
import snapshots
from stations import all_stations, station

PAGE = (__file__.rsplit("/", 1)[0]) + "/kitchen.html"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await _retire_previous_sessions(why="shutting down; closing the session")


app = FastAPI(lifespan=lifespan)
handler = SmallWebRTCRequestHandler()

# Each session is a background task of the request that offered it, and lasts
# as long as the display stays connected — indefinitely. Uvicorn waits for
# background tasks on shutdown with no limit by default, so every stop sat
# out systemd's TimeoutStopSec and ended in SIGKILL, skipping every finally.
# After the grace period uvicorn cancels them, which runs the sessions'
# cleanup, and the lifespan hook then closes whatever peer is left.
GRACEFUL_SHUTDOWN = 2

# One display per station (stations.yaml), so one session per station. aiortc
# cannot reliably tell that a browser has gone away — it infers it from a
# keepalive that stops arriving — so a page reload leaves the previous peer
# connection, and its pipeline, running. Two live pipelines for one display
# means two OpenAI sessions both billing and both answering. Pipecat's own
# SINGLE connection mode refuses the newcomer instead, which would strand the
# display after every reload, so last-one-wins is enforced here — within a
# station, so the bedroom reloading never cuts off the kitchen.
live: dict[str, set[SmallWebRTCConnection]] = {}


async def _retire_previous_sessions(
    station: str | None = None, why: str = "replacing the previous session"
) -> None:
    for place, connections in live.items():
        if station is not None and place != station:
            continue
        for connection in list(connections):
            logger.info(f"{why} at {place}: {connection.pc_id}")
            try:
                await connection.disconnect()
            except Exception as err:  # noqa: BLE001
                logger.warning(f"could not close {connection.pc_id}: {err}")
            connections.discard(connection)


@app.get("/")
async def page():
    """The kitchen display itself."""
    # no-store: the appliance must pick up an edited page on reload rather than
    # serve a cached copy from a browser we cannot easily reach into.
    with open(PAGE, encoding="utf-8") as f:
        html = f.read().replace('"{{owner}}"', json.dumps(roles.OWNER)).replace('"{{message_tool}}"', json.dumps(roles.MESSAGE_TOOL))
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


FONTS = {"Mondwest-Regular.woff2", "RulesCompressed-Regular.woff2"}


@app.get("/fonts/{name}")
async def font(name: str):
    """The Iris portal's typefaces, for the logo a station shows asleep."""
    if name not in FONTS:
        raise HTTPException(status_code=404)
    return FileResponse(
        (__file__.rsplit("/", 1)[0]) + f"/fonts/{name}", media_type="font/woff2",
        headers={"Cache-Control": "max-age=604800"},
    )


@app.post("/api/offer")
async def offer(request: SmallWebRTCRequest, background_tasks: BackgroundTasks):
    """Answer a WebRTC offer and start a pipeline for it."""
    asked = (request.request_data or {}).get("station") if isinstance(request.request_data, dict) else None
    place = station(asked)
    if place is None:
        known = ", ".join(all_stations())
        logger.warning(f"offer for unknown station {asked!r} refused (known: {known})")
        raise HTTPException(404, f"No station called {asked!r}. Known: {known}.")

    # No pc_id means a freshly loaded page rather than a renegotiation.
    if not request.pc_id:
        await _retire_previous_sessions(place.id)

    async def start(connection: SmallWebRTCConnection):
        live.setdefault(place.id, set()).add(connection)

        @connection.event_handler("closed")
        async def _gone(closed: SmallWebRTCConnection):
            live.get(place.id, set()).discard(closed)

        background_tasks.add_task(
            bot.bot,
            SmallWebRTCRunnerArguments(webrtc_connection=connection, body={"station": place.id}),
        )

    return await handler.handle_web_request(request=request, webrtc_connection_callback=start)


@app.patch("/api/offer")
async def candidate(request: SmallWebRTCPatchRequest):
    """Accept trickled ICE candidates. The kitchen page sends none."""
    await handler.handle_patch_request(request)
    return {"status": "success"}


_registry = devices.Registry()
CLIMATE_CLASSES = {"temperature": "temperature", "carbon_dioxide": "co2", "humidity": "humidity"}


@app.get("/api/climate/{at}")
async def climate(at: str):
    """The room's readings for a station with `climate:` set, for the top bar."""
    place = station(at)
    if place is None or not place.climate:
        raise HTTPException(404)
    out: dict[str, float] = {}
    for sensor in await _registry.sensors():
        key = CLIMATE_CLASSES.get(sensor.attributes.get("device_class"))
        if sensor.area != place.area or not key or key in out:
            continue
        fresh = await _registry.current(sensor)
        try:
            out[key] = float(fresh.state)
        except ValueError:
            continue
    return out


PREVIEW_EVERY = 0.125  # the phone streams 8 fps


@app.get("/api/look/{token}/live")
async def look_live(token: str):
    """The camera stream while `look_here` lasts, as MJPEG for an <img>."""
    watch = snapshots.watching(token)
    if watch is None:
        raise HTTPException(404)

    async def frames():
        shown = 0
        while snapshots.watching(token) is watch:
            count, jpeg = await asyncio.to_thread(watch.preview)
            if count != shown:
                shown = count
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            await asyncio.sleep(PREVIEW_EVERY)

    return StreamingResponse(
        frames(), media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kitchen voice agent server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    logger.info(f"kitchen display served on http://{args.host}:{args.port}/")
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN,
    )
