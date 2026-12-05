#!/usr/bin/env python3
"""Getting a message out of the kitchen to Alex.

Errands go in from WhatsApp; this is the other direction. Three things use
it: Nonno asking the assistant to tell Alex something, an alert when Nonno
says he has fallen or feels unwell, and the assistant's own health ("the
kitchen display has been offline for twenty minutes").

WhatsApp first, through the Hermes bridge on loopback — that is where
Alex already reads everything the house sends him, and a message from
the bridge's own `/send` is not echoed back into Hermes as if he had typed it.
If the bridge is down, Home Assistant's phone push, and for anything urgent
email as well, so an alert never depends on one service being up.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.request
from pathlib import Path

from loguru import logger

import config
from house import ha_call, http_error_detail
import roles

BRIDGE = os.environ.get("KITCHEN_WHATSAPP_BRIDGE", config.service("whatsapp_bridge"))
DIRECTORY = Path(os.environ.get("HERMES_CHANNELS", config.service("hermes_channels"))).expanduser()

# Fallbacks, as Home Assistant notify services.
PHONE = os.environ.get("KITCHEN_NOTIFY_PHONE", config.entity("notify_phone"))
EMAIL = os.environ.get("KITCHEN_NOTIFY_EMAIL", config.entity("notify_email"))

# Alerts are rate-limited per reason, so a frightened man repeating "help" ten
# times sends one alert, not ten — but a second, different alert still goes.
ALERT_COOLDOWN = float(os.environ.get("KITCHEN_ALERT_COOLDOWN", "300"))

_last_alert: dict[str, float] = {}


def chat_id() -> str | None:
    """Alex's WhatsApp chat, as Hermes' gateway knows it."""
    if explicit := os.environ.get("KITCHEN_WHATSAPP_CHAT"):
        return explicit
    try:
        directory = json.loads(DIRECTORY.read_text())
        chats = directory.get("platforms", {}).get("whatsapp", [])
        for chat in chats:
            if chat.get("type") == "dm":
                return chat.get("id")
    except Exception as err:  # noqa: BLE001
        logger.debug(f"no WhatsApp chat id from {DIRECTORY}: {err}")
    return None


def _post(path: str, body: dict, timeout: float = 20) -> dict:
    request = urllib.request.Request(
        f"{BRIDGE}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(request, timeout=timeout).read() or b"{}")


async def whatsapp(text: str, media: str | None = None) -> bool:
    chat = chat_id()
    if not chat:
        return False
    try:
        if media and Path(media).exists():
            reply = await asyncio.to_thread(
                _post, "/send-media",
                {"chatId": chat, "filePath": media, "mediaType": "image", "caption": text},
            )
        else:
            reply = await asyncio.to_thread(_post, "/send", {"chatId": chat, "message": text})
        return bool(reply.get("success", True))
    except Exception as err:  # noqa: BLE001
        logger.warning(f"WhatsApp bridge did not take the message: {http_error_detail(err)}")
        return False


async def push(text: str, title: str = "Kitchen") -> bool:
    if not PHONE:
        return False
    try:
        await ha_call("notify", PHONE, {"title": title, "message": text})
        return True
    except Exception as err:  # noqa: BLE001
        logger.warning(f"phone push failed: {http_error_detail(err)}")
        return False


async def email(text: str, title: str) -> bool:
    if not EMAIL:
        return False
    try:
        await ha_call("notify", EMAIL, {"title": title, "message": text})
        return True
    except Exception as err:  # noqa: BLE001
        logger.warning(f"alert email failed: {http_error_detail(err)}")
        return False


async def tell_owner(text: str, media: str | None = None) -> dict:
    """An ordinary message. WhatsApp, else the phone."""
    if await whatsapp(text, media):
        logger.info(f"outbox: WhatsApp to {roles.OWNER}: {text!r}")
        return {"ok": True, "sent_by": "WhatsApp"}
    if await push(text):
        logger.info(f"outbox: phone push to {roles.OWNER}: {text!r}")
        return {"ok": True, "sent_by": "phone notification"}
    return {"error": "Neither WhatsApp nor the phone notification went through."}


async def alert(reason: str, text: str, media: str | None = None) -> dict:
    """Something urgent. Every channel at once, rate-limited per reason."""
    now = time.monotonic()
    key = reason.strip().lower()[:40]
    if now - _last_alert.get(key, -1e9) < ALERT_COOLDOWN:
        return {"ok": True, "note": f"{roles.OWNER} was alerted about this a moment ago."}
    _last_alert[key] = now
    title = "⚠️ Kitchen alert"
    sent = await asyncio.gather(
        whatsapp(f"{title}: {text}", media), push(text, title), email(text, title)
    )
    channels = [name for name, ok in zip(("WhatsApp", "phone", "email"), sent) if ok]
    logger.warning(f"ALERT ({reason}): {text!r} -> {', '.join(channels) or 'NOTHING WENT OUT'}")
    if not channels:
        _last_alert.pop(key, None)
        return {"error": "The alert could not be sent by any route."}
    return {"ok": True, "sent_by": channels}
