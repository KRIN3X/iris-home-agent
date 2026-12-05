"""What the portal shows, read from where the house already keeps it.

- history:   conversations.db (stations that keep transcripts, and the audio
             of each line heard: voice_review), errands.db
             (WhatsApp), the kitchen-voice journal (what happened at stations
             that keep no transcript), portal.db (this terminal);
- topology:  stations.yaml, Home Assistant's own registry, Frigate, and the
             services on this machine;
- pipeline:  the live agent's actual configuration and a probe of each
             service it depends on.

Nothing here writes to the agent's stores.
"""

from __future__ import annotations

import asyncio
import json
import re
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta
from importlib import metadata
from pathlib import Path

import config
import roles
import bot
import devices
import voice_review
from house import VOICE_SWITCH, ha_get, ha_template, voice_model, wake_words
from stations import all_stations

import agent

CONVERSATIONS = config.data("conversations.db")
ERRANDS = config.data("errands.db")
HOST = config.setting("server", "address") or "127.0.0.1"
SERVER = config.setting("server", "name") or "server"


def _host_port(url: str, port: int) -> tuple[str, int]:
    parsed = urllib.parse.urlparse(url if "//" in url else f"//{url}")
    return parsed.hostname or "127.0.0.1", parsed.port or port


def store_voice_live() -> str | None:
    """The voice kitchen-voice is speaking with now. bot.GEMINI_VOICE is only
    what it was when the portal started."""
    try:
        return json.loads(VOICE_SWITCH.read_text()).get("live")
    except (FileNotFoundError, json.JSONDecodeError):
        return None

# -- probes ---------------------------------------------------------------

SERVICES = {
    "kitchen_voice": ("127.0.0.1", 7860, "kitchen-voice (Pipecat)"),
    "home_assistant": (*_host_port(config.service("home_assistant"), 8123), "Home Assistant"),
    "frigate": (*_host_port(config.service("frigate"), 5000), "Frigate"),
    "mqtt": ("127.0.0.1", 1883, "Mosquitto"),
    "wake_shared": ("127.0.0.1", 10400, "openWakeWord"),
    "wake_bedroom": ("127.0.0.1", 10401, "openWakeWord (bedroom)"),
    "whisper": ("127.0.0.1", 10300, "faster-whisper"),
    "hermes_api": (*_host_port(config.service("hermes"), 8642), "Hermes API"),
    "whatsapp_bridge": (*_host_port(config.service("whatsapp_bridge"), 3000), "WhatsApp bridge"),
    "music_assistant": ("127.0.0.1", 8095, "Music Assistant"),
    "hermes_dashboard": ("127.0.0.1", 9119, "Hermes dashboard"),
    "housemap": (HOST, 8111, "housemap"),
}

_probe_cache: dict[tuple[str, int], tuple[float, bool]] = {}


def _tcp(host: str, port: int, timeout: float = 0.8) -> bool:
    key = (host, port)
    hit = _probe_cache.get(key)
    if hit and time.monotonic() - hit[0] < 10:
        return hit[1]
    try:
        with socket.create_connection((host, port), timeout=timeout):
            ok = True
    except OSError:
        ok = False
    _probe_cache[key] = (time.monotonic(), ok)
    return ok


async def services() -> dict[str, dict]:
    keys = list(SERVICES)
    results = await asyncio.gather(*(asyncio.to_thread(_tcp, h, p) for h, p, _ in SERVICES.values()))
    return {
        k: {"label": SERVICES[k][2], "port": SERVICES[k][1], "up": ok}
        for k, ok in zip(keys, results)
    }


# -- journal --------------------------------------------------------------

_JOURNAL_PATTERNS = [
    (re.compile(r"wake word heard at (\w+): (\S+)"), lambda m: (m[1], "wake", f"wake word “{m[2]}”")),
    (re.compile(r"\| bot:_connected:\d+ - (\w+) display connected"), lambda m: (m[1], "link", "display connected")),
    (re.compile(r"\| bot:_disconnected:\d+ - (\w+) display disconnected"), lambda m: (m[1], "link", "display disconnected")),
    (re.compile(r"gemini has no credit left; (\w+) cannot answer"), lambda m: (m[1], "error", "model out of credit")),
    (re.compile(r"(\w+) display offline for (\d+) min"), lambda m: (m[1], "offline", f"offline {m[2]} min")),
]
# KITCHEN_VOICE_LOG_TRANSCRIPT=1 logs each utterance, without its station.
_HEARD = re.compile(r"- heard: (['\"])(.*)\1 \(sign-off: (True|False)\)$")
# An utterance belongs to the last wake word if it came this soon after it.
HEARD_WINDOW = timedelta(minutes=4)
_journal_cache: dict[int, tuple[float, list[dict]]] = {}


def _journal(days: int) -> list[dict]:
    """Station events from the kitchen-voice journal, oldest first.

    `heard` events carry the station of the wake word just before them;
    the journal itself does not say, so this is an attribution, and an
    utterance with no wake word in the window before it is left out.
    """
    hit = _journal_cache.get(days)
    if hit and time.monotonic() - hit[0] < 90:
        return hit[1]
    grep = ("wake word heard at|display connected|display disconnected|no credit left|"
            "display offline for|- heard: ")
    try:
        out = subprocess.run(
            ["journalctl", "--user", "-u", "kitchen-voice", "--since", f"-{days}d", "--no-pager",
             "-o", "short-iso", "--grep", grep],
            capture_output=True, text=True, timeout=45,
        ).stdout
    except Exception:  # noqa: BLE001
        out = ""
    events: list[dict] = []
    last_offline: dict[str, str] = {}
    last_wake: tuple[datetime, str, str] | None = None
    for line in out.splitlines():
        stamp = line.split(" ", 1)[0]
        if m := _HEARD.search(line):
            text = m[2].strip()
            try:
                at = datetime.fromisoformat(stamp).replace(tzinfo=None)
            except ValueError:
                continue
            if text and last_wake and at - last_wake[0] <= HEARD_WINDOW:
                events.append({"at": stamp[:19], "station": last_wake[1], "kind": "heard",
                               "text": text, "wake": last_wake[2], "sign_off": m[3] == "True"})
                last_wake = (at, last_wake[1], last_wake[2])
            continue
        for pattern, build in _JOURNAL_PATTERNS:
            if m := pattern.search(line):
                station, kind, text = build(m)
                if kind == "offline":
                    # One every ten minutes while it is down; keep the hour marks.
                    minutes = int(m[2])
                    if minutes % 60 > 9 and last_offline.get(station):
                        break
                    last_offline[station] = stamp
                else:
                    last_offline.pop(station, None)
                if kind == "wake":
                    try:
                        last_wake = (datetime.fromisoformat(stamp).replace(tzinfo=None), station, stamp[:19])
                    except ValueError:
                        pass
                events.append({"at": stamp[:19], "station": station, "kind": kind, "text": text})
                break
    _journal_cache[days] = (time.monotonic(), events)
    return events


def _journal_conversations(events: list[dict]) -> list[dict]:
    """Utterances after one wake word, as one conversation, newest first."""
    out: dict[str, dict] = {}
    for e in events:
        if e["kind"] != "heard":
            continue
        c = out.setdefault(e["wake"], {
            "id": f"journal:{e['station']}:{e['wake']}", "started": e["wake"], "ended": e["at"],
            "people": [], "count": 0, "title": e["text"][:90], "source": "journal",
        })
        c["ended"] = e["at"]
        c["count"] += 1
    return sorted(out.values(), key=lambda c: c["started"], reverse=True)


def station_links() -> dict[str, dict]:
    """Per station: last connected / disconnected, from the journal."""
    state: dict[str, dict] = {}
    for e in _journal(2):
        if e["kind"] in ("link", "offline"):
            s = state.setdefault(e["station"], {})
            if e["text"] == "display connected":
                s["connected"] = e["at"]
                s.pop("offline", None)
            elif e["text"] == "display disconnected":
                s["disconnected"] = e["at"]
            else:
                s["offline"] = e["text"]
        if e["kind"] == "wake":
            state.setdefault(e["station"], {})["last_wake"] = e["at"]
    return state


# -- history --------------------------------------------------------------


def _ro(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    return db


def _short_device(text: str) -> str:
    for needle, short in (("Echo Show", "Echo Show 5"), ("S9", "Galaxy S9 edge")):
        if needle in text:
            return short
    return text.split(",")[0][:40]


def history(settings: dict) -> list[dict]:
    days = settings["history_days"]
    since = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    rules = devices.policy()
    groups: list[dict] = []
    journal = _journal(days) if settings["history_events"] else []

    convs: dict[str, list[dict]] = {}
    if CONVERSATIONS.exists():
        with closing(_ro(CONVERSATIONS)) as db:
            rows = db.execute(
                "SELECT c.id, c.station, c.started, c.ended, c.people, COUNT(l.id) AS n, "
                "(SELECT text FROM lines WHERE conversation = c.id AND who != 'Iris' ORDER BY at LIMIT 1) AS first "
                "FROM conversations c LEFT JOIN lines l ON l.conversation = c.id "
                "WHERE c.started >= ? GROUP BY c.id ORDER BY c.started DESC",
                (since,),
            ).fetchall()
        for r in rows:
            convs.setdefault(r["station"], []).append({
                "id": f"voice:{r['id']}",
                "started": r["started"],
                "ended": r["ended"],
                "people": [p for p in (r["people"] or "").split(",") if p],
                "count": r["n"],
                "title": (r["first"] or "").strip()[:90] or "(Iris only)",
            })

    for st in all_stations().values():
        events = [e for e in journal if e["station"] == st.id]
        wakes = sum(1 for e in events if e["kind"] == "wake")
        kept = convs.get(st.id, [])
        if not st.keep_conversations:
            kept = _journal_conversations(events)
        groups.append({
            "id": st.id,
            "kind": "voice",
            "label": rules.room_name(st.area).removeprefix("the ").capitalize(),
            "device": _short_device(st.device),
            "input": "voice · wake word",
            "kept": st.keep_conversations,
            "note": None if st.keep_conversations else
                "No transcript store here (keep_conversations is off). These are what the service "
                "journal heard after each wake word: the person's side only.",
            "conversations": kept,
            "events": [e for e in events if e["kind"] != "heard"][-200:][::-1],
            "wakes": wakes,
        })

    if settings["history_errands"] and ERRANDS.exists():
        with closing(_ro(ERRANDS)) as db:
            rows = db.execute(
                "SELECT * FROM errands WHERE queued_at >= ? ORDER BY queued_at DESC", (since,)
            ).fetchall()
        groups.append({
            "id": "whatsapp",
            "kind": "errand",
            "label": "WhatsApp",
            "device": "via Hermes",
            "input": "text · errands",
            "kept": True,
            "note": None,
            "conversations": [{
                "id": f"errand:{r['id']}",
                "started": r["queued_at"],
                "ended": r["settled_at"],
                "people": [p for p in (r["sender"], r["recipient"]) if p],
                "count": 2 if r["reply"] else 1,
                "title": r["message"][:90],
                "state": r["state"],
                "kind": r["kind"],
            } for r in rows],
            "events": [],
        })

    with closing(agent.connect()) as db:
        rows = db.execute(
            "SELECT s.id, s.started, s.operator, s.room, s.title, COUNT(m.id) AS n, MAX(m.at) AS last "
            "FROM sessions s LEFT JOIN messages m ON m.session = s.id AND m.role IN ('user','iris') "
            "WHERE s.started >= ? GROUP BY s.id HAVING n > 0 ORDER BY s.started DESC",
            (since,),
        ).fetchall()
    groups.append({
        "id": "portal",
        "kind": "text",
        "label": "Portal",
        "device": "this terminal",
        "input": "text · typed",
        "kept": True,
        "note": None,
        "conversations": [{
            "id": f"portal:{r['id']}",
            "started": r["started"],
            "ended": r["last"],
            "people": [r["operator"]],
            "count": r["n"],
            "title": r["title"] or "(empty)",
            "room": r["room"],
        } for r in rows],
        "events": [],
    })
    return groups


def conversation(cid: str, settings: dict) -> dict | None:
    kind, _, raw = cid.partition(":")
    if kind == "journal":
        station, _, wake = raw.partition(":")
        lines = [
            {"at": e["at"], "who": "heard", "role": "user", "text": e["text"],
             "meta": {"sign_off": e["sign_off"]}}
            for e in _journal(settings["history_days"])
            if e["kind"] == "heard" and e["station"] == station and e["wake"] == wake
        ]
        if not lines:
            return None
        lines.insert(0, {"at": wake, "who": "wake", "role": "system", "text": f"wake word at {station}"})
        return {"id": cid, "station": station, "started": wake, "lines": lines, "source": "journal"}
    if not raw.isdigit():
        return None
    num = int(raw)
    if kind == "voice":
        with closing(_ro(CONVERSATIONS)) as db:
            head = db.execute("SELECT * FROM conversations WHERE id = ?", (num,)).fetchone()
            if not head:
                return None
            lines = db.execute(
                "SELECT id, at, who, text FROM lines WHERE conversation = ? ORDER BY at, id", (num,)
            ).fetchall()
        heard = voice_review.lines_with_audio(num)
        out = [
            {"at": l["at"], "who": l["who"], "role": "iris" if l["who"] == "Iris" else "user", "text": l["text"],
             **({"audio": l["id"]} if l["id"] in heard else {})}
            for l in lines
            if settings["history_iris"] or l["who"] != "Iris"
        ]
        return {"id": cid, "station": head["station"], "started": head["started"], "lines": out}
    if kind == "errand":
        with closing(_ro(ERRANDS)) as db:
            r = db.execute("SELECT * FROM errands WHERE id = ?", (num,)).fetchone()
        if not r:
            return None
        lines = [{
            "at": r["queued_at"], "who": r["sender"] or roles.OWNER, "role": "user",
            "text": r["message"],
            "meta": {"kind": r["kind"], "to": r["recipient"], "station": r["station"] or "any"},
        }]
        lines.append({
            "at": r["settled_at"] or r["queued_at"], "who": "Iris", "role": "system",
            "text": f"{r['kind']} → {r['recipient']} · {r['state']}"
                    + (f" · delivered at {r['station']}" if r["station"] else ""),
        })
        if r["reply"]:
            lines.append({"at": r["settled_at"] or "", "who": r["recipient"], "role": "user", "text": r["reply"]})
        return {"id": cid, "station": "whatsapp", "started": r["queued_at"], "lines": lines}
    if kind == "portal":
        with closing(agent.connect()) as db:
            head = db.execute("SELECT * FROM sessions WHERE id = ?", (num,)).fetchone()
            if not head:
                return None
            rows = db.execute("SELECT * FROM messages WHERE session = ? ORDER BY id", (num,)).fetchall()
        lines = []
        for m in rows:
            meta = json.loads(m["meta"] or "{}")
            who = head["operator"] if m["role"] == "user" else "Iris"
            lines.append({"at": m["at"], "who": who, "role": m["role"], "text": m["text"], "meta": meta})
        return {"id": cid, "station": "portal", "started": head["started"], "session": num, "lines": lines}
    return None


# -- topology -------------------------------------------------------------

_HA_TEMPLATE = (Path(__file__).with_name("topology.j2")).read_text()
_ha_cache: tuple[float, list[dict]] = (0.0, [])

PROTOCOL_BY_INTEGRATION = {
    "androidtv": "ADB",
    "braviatv": "Bravia REST",
    "cast": "Cast",
    "sonoff": "eWeLink LAN",
    "switchbot": "BLE",
    "mqtt": "MQTT",
    "music_assistant": "Music Assistant",
}


async def _ha_entities() -> list[dict]:
    global _ha_cache
    if time.monotonic() - _ha_cache[0] < 20 and _ha_cache[1]:
        return _ha_cache[1]
    try:
        items = json.loads(await ha_template(_HA_TEMPLATE))
    except Exception:  # noqa: BLE001
        return _ha_cache[1]
    _ha_cache = (time.monotonic(), items)
    return items


def _frigate_camera() -> dict:
    try:
        stats = json.loads(urllib.request.urlopen(config.service("frigate") + "/api/stats", timeout=2).read())
        cam = stats.get("cameras", {}).get(config.camera("kitchen"), {})
        return {"fps": cam.get("camera_fps"), "detect_fps": cam.get("detection_fps")}
    except Exception:  # noqa: BLE001
        return {}


async def topology() -> dict:
    rules = devices.policy()
    links = station_links()
    ents, svc, cam = await asyncio.gather(_ha_entities(), services(), asyncio.to_thread(_frigate_camera))
    nodes: list[dict] = []
    edges: list[dict] = []

    def node(**kw):
        nodes.append(kw)
        return kw["id"]

    def edge(src, dst, label, direction="in"):
        edges.append({"src": src, "dst": dst, "label": label, "dir": direction})

    hub_up = svc["kitchen_voice"]["up"]
    node(id="core", room="server", kind="core", label="Iris core", sub=f"kitchen-voice · :7860",
         io=["in", "out"], caps=["Pipecat pipeline", f"{voice_model()} live model", "32 tools"],
         status="up" if hub_up else "down", ip=HOST)
    node(id="ha", room="server", kind="hub", label="Home Assistant", sub=":8123 · REST",
         io=[], caps=["device registry", "areas", "services"],
         status="up" if svc["home_assistant"]["up"] else "down")
    node(id="frigate", room="server", kind="hub", label="Frigate", sub="go2rtc · OpenVINO",
         io=[], caps=["person detection", "face recognition", "door-watch"],
         status="up" if svc["frigate"]["up"] else "down")
    node(id="ma", room="server", kind="hub", label="Music Assistant", sub=":8095",
         io=[], caps=["SendSpin", "Cast"], status="up" if svc["music_assistant"]["up"] else "down")
    node(id="hermes", room="server", kind="hub", label="Hermes", sub=":8642 · WhatsApp :3000",
         io=[], caps=["long-term memory", "errands", "WhatsApp bridge"],
         status="up" if svc["hermes_api"]["up"] and svc["whatsapp_bridge"]["up"] else
                ("partial" if svc["hermes_api"]["up"] or svc["whatsapp_bridge"]["up"] else "down"))
    edge("ha", "core", "REST", "both")
    edge("frigate", "core", "HTTP · MQTT", "in")
    edge("core", "ma", "REST", "out")
    edge("hermes", "core", "OpenAI-compat · errands", "both")

    players = {e["id"]: e for e in ents if "music_assistant" in (e.get("ids") or [])}

    for st in all_stations().values():
        ip = st.adb.split(":")[0] if st.adb else ""
        reachable = await asyncio.to_thread(_tcp, ip, 5555) if ip else None
        link = links.get(st.id, {})
        connected = bool(link.get("connected")) and (link.get("disconnected", "") <= link.get("connected", ""))
        status = "up" if reachable and not link.get("offline") else ("partial" if reachable else "down")
        ins, outs = ["microphone"], ["speaker", "screen"]
        if st.front_camera:
            ins.append("front camera")
        if st.player and st.player in players:
            outs.append("music · SendSpin")
        sid = node(
            id=f"station:{st.id}", room=st.area, kind="station", label=_short_device(st.device),
            sub=f"station “{st.id}” · {ip}", io=["in", "out"], caps=ins + outs, ins=ins, outs=outs,
            status=status, ip=ip,
            detail={"theme": st.theme, "language": st.language, "app": st.browser,
                    "speaker": st.speaker or "by face", "wake_port": st.wake_port or 10400,
                    "last_connected": link.get("connected"), "last_wake": link.get("last_wake"),
                    "offline": link.get("offline"), "adb_reachable": reachable,
                    "session": "connected" if connected else "not connected"},
        )
        edge(sid, "core", "WebRTC · Opus", "both")
        if st.player and st.player in players:
            edge("ma", sid, "SendSpin", "out")

    fps = cam.get("fps")
    node(id="camera:kitchen", room="kitchen", kind="sensor", label=config.camera("kitchen_model") or "camera",
         sub=" · ".join(p for p in ("kitchen camera", config.camera("kitchen_address")) if p),
         io=["in"], caps=["video 2304×1296", "faces", "occupancy", "front door"], ins=["video", "faces", "front door"],
         status="up" if fps else "down", ip=config.camera("kitchen_address"),
         detail={"camera_fps": fps, "detection_fps": cam.get("detect_fps")})
    edge("camera:kitchen", "frigate", "RTSP", "in")

    by_device: dict[str, dict] = {}
    for e in ents:
        ids = e.get("ids") or []
        if "music_assistant" in ids or e["id"].startswith("binary_sensor.front_door"):
            continue
        key = e.get("device") or e["id"]
        d = by_device.setdefault(key, {"ents": [], "area": e.get("area"), "maker": e.get("maker"),
                                       "model": e.get("model"), "ids": ids})
        d["ents"].append(e)
        d["area"] = d["area"] or e.get("area")

    spoken = rules.device_names
    for name, d in by_device.items():
        ents_ = d["ents"]
        domain = ents_[0]["id"].split(".")[0]
        is_sensor = all(x["id"].split(".")[0] in ("sensor", "binary_sensor") for x in ents_)
        via = next((i for i in d["ids"] if i in PROTOCOL_BY_INTEGRATION), None)
        if not via and (d.get("maker") or "").lower() == "switchbot":
            via = "switchbot"
        proto = PROTOCOL_BY_INTEGRATION.get(via or "", via or "HA")
        label = spoken.get(ents_[0]["id"], name)
        label = label[:1].upper() + label[1:]
        unavailable = all(x["state"] in ("unavailable", "unknown") for x in ents_)
        readings = {}
        for x in ents_:
            if x["id"].startswith("sensor."):
                unit = {"temperature": "°C", "humidity": "%", "carbon_dioxide": "ppm"}.get(x.get("class"), "")
                readings[x.get("class") or x["id"]] = f"{x['state']}{unit}"
        caps = list(readings.values()) if readings else [domain.replace("_", " ")]
        did = f"ha:{ents_[0]['id']}"
        music = [p for p in players.values() if p.get("model") and (p.get("device") or "") and (
            (p["device"] in name) or (p.get("model") or "") in (d.get("model") or ""))]
        state = ents_[0]["state"]
        node(id=did, room=d["area"] or "elsewhere", kind="sensor" if is_sensor else "actuator",
             label=label[:28], sub=f"{d.get('maker') or ''} {d.get('model') or ''}".strip()[:40],
             io=["in"] if is_sensor else ["out"], caps=caps + (["music"] if music else []),
             status="down" if unavailable else "up",
             detail={"entities": [x["id"] for x in ents_], "state": state if not is_sensor else None,
                     "via": proto, **readings})
        if is_sensor:
            edge(did, "ha", proto, "in")
        else:
            edge("ha", did, proto, "out")
            for p in music:
                edge("ma", did, "Cast", "out")

    node(id="whatsapp", room="remote", kind="remote", label="WhatsApp", sub=f"{roles.OWNER}'s phone",
         io=["in", "out"], caps=["errands in", "messages · alerts · photos out"],
         status="up" if svc["whatsapp_bridge"]["up"] else "down")
    edge("whatsapp", "hermes", "WhatsApp bridge", "both")
    node(id="portal", room="remote", kind="remote", label="Iris portal", sub="this terminal · LAN",
         io=["in", "out"], caps=["text in", "text out"], status="up")
    edge("portal", "core", "HTTP · text agent", "both")

    rooms = {"server": f"{SERVER} · {HOST}", "remote": "Beyond the room"}
    for n in nodes:
        if n["room"] not in rooms:
            rooms[n["room"]] = rules.room_name(n["room"]).removeprefix("the ").capitalize() \
                if n["room"] != "elsewhere" else "No area"
    return {"nodes": nodes, "edges": edges, "rooms": rooms}


# -- pipeline -------------------------------------------------------------


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return ""


_ha_version: str = ""


async def pipeline(settings: dict) -> dict:
    global _ha_version
    svc = await services()
    if not _ha_version:
        try:
            _ha_version = (await ha_get("config", timeout=4)).get("version", "")
        except Exception:  # noqa: BLE001
            pass
    provider = voice_model()
    wake = ",".join(wake_words())
    text_model = settings["gemini_model"] if settings["provider"] == "gemini" else settings["openai_model"]
    up = lambda k: "up" if svc[k]["up"] else "down"  # noqa: E731
    live = "gemini" if provider == "gemini" else "openai"

    voice_up = up("kitchen_voice")
    columns = ["input", "gate", "context", "model", "tools", "output"]
    nodes = [
        dict(id="mic", col=0, row=0, label="Station mic", sub="WebRTC · Opus · 16 kHz", status=voice_up,
             info="Each station's page owns its microphone and streams it to the server over WebRTC."),
        dict(id="camera", col=0, row=1, label="Kitchen camera", sub=" · ".join(p for p in (config.camera("kitchen_model"), "RTSP") if p),
             info="One go2rtc connection to the camera, restreamed to Frigate and the camera eye."),
        dict(id="errand", col=0, row=2, label="WhatsApp errand", sub=f"{roles.OWNER} → Hermes",
             info="Errands sent from WhatsApp: tell, ask or do, at a time or when someone walks in."),
        dict(id="text", col=0, row=3, label="Portal prompt", sub="typed · this terminal", status="up",
             info="What you type here."),
        dict(id="echo", col=1, row=0, label="EchoGate", sub="drops her own voice", status=voice_up,
             info="These devices have no echo cancellation: audio is gated while Iris speaks, plus a hangover."),
        dict(id="frigate", col=1, row=1, label="Frigate", sub="OpenVINO · faces · door", status=up("frigate"),
             info="Person detection on the CPU, VAAPI decode on the Vega iGPU, face recognition, door-watch."),
        dict(id="errands", col=1, row=2, label="Errand queue", sub="errands.db · delivery rules",
             info="Delivered at the station where the person is recognised, or the one named."),
        dict(id="wake", col=2, row=0, label="openWakeWord", sub=f"Wyoming :10400 · “{wake}”",
             status=up("wake_shared"), info="Local wake word; the bedroom has its own stricter instance on :10401."),
        dict(id="situation", col=2, row=1, label="Situation", sub="faces · count · scene captions",
             info="Who the camera sees, the people count, the front door, and a periodic scene caption."),
        dict(id="context", col=2, row=2, label="Briefing", sub="people · rules · memory",
             info="people.yaml, standing rules, recent facts and the house state, at every wake."),
        dict(id="gemini", col=3, row=0, label="Gemini Live", sub=bot.GEMINI_MODEL.removeprefix("models/"),
             active=live == "gemini", status=voice_up if live == "gemini" else "idle",
             info=f"Native-audio speech-to-speech, voice {store_voice_live() or bot.GEMINI_VOICE}. Context-window compression on."),
        dict(id="openai", col=3, row=1, label="OpenAI Realtime", sub="fallback · voice_model file",
             active=live == "openai", status=voice_up if live == "openai" else "idle",
             info="Switch with the voice provider setting; takes effect when kitchen-voice restarts."),
        dict(id="textmodel", col=3, row=3, label="Text twin", sub=text_model, active=True, status="up",
             info="This portal: the same prompt and tools over the provider's chat API."),
        dict(id="ha", col=4, row=0, label="Home Assistant", sub=f"REST :8123 · {_ha_version}",
             status=up("home_assistant"), info="Devices by area, sensors, TV control, shopping list."),
        dict(id="ma", col=4, row=1, label="Music Assistant", sub=":8095 · SendSpin · Cast",
             status=up("music_assistant"), info="Music on the station's own player."),
        dict(id="hermes", col=4, row=2, label="Hermes agent", sub=":8642 · memory · web",
             status=up("hermes_api"), info="Nous Research's Hermes: long-term memory, skills and web, as one tool."),
        dict(id="stores", col=4, row=3, label="SQLite stores", sub="memory · habits · errands · talk",
             info="memory.db, habits.db, errands.db, conversations.db."),
        dict(id="speech", col=5, row=0, label="Speech", sub="WebRTC audio → speaker", status=voice_up,
             info="Streamed back on the same peer connection."),
        dict(id="captions", col=5, row=1, label="Captions", sub="RTVI → station screen", status=voice_up,
             info="Her words, sentence by sentence, in step with the audio."),
        dict(id="whatsapp", col=5, row=2, label="WhatsApp", sub="bridge :3000 · alerts · replies",
             status=up("whatsapp_bridge"), info=f"Errand replies, alerts with a camera photo, messages for {roles.OWNER}."),
        dict(id="reply", col=5, row=3, label="Portal reply", sub="text + tool trace", status="up",
             info="What you read here."),
    ]
    edges = [
        ("mic", "echo"), ("echo", "wake"), ("wake", live),
        ("camera", "frigate"), ("frigate", "situation"), ("situation", live),
        ("errand", "errands"), ("errands", "context"), ("context", live), ("context", "textmodel"),
        ("text", "textmodel"),
        (live, "ha"), (live, "ma"), (live, "hermes"), (live, "stores"),
        ("textmodel", "ha"), ("textmodel", "hermes"), ("textmodel", "stores"),
        (live, "speech"), (live, "captions"), ("hermes", "whatsapp"), ("textmodel", "reply"),
    ]
    stack = [
        ("runtime", f"Python {sys.version.split()[0]}"),
        ("pipeline", f"Pipecat {_version('pipecat-ai')}"),
        ("server", f"FastAPI {_version('fastapi')} · uvicorn"),
        ("transport", f"aiortc SmallWebRTC {_version('aiortc')}"),
        ("stations", "Android WebView · home.iris.station"),
        ("voice", f"{bot.GEMINI_MODEL.removeprefix('models/')}" if live == "gemini" else "gpt-realtime"),
        ("wake", "openWakeWord · Wyoming"),
        ("vad", "Silero VAD"),
        ("speaker id", "WeSpeaker · sherpa-onnx"),
        ("vision", "Frigate · OpenVINO · VAAPI"),
        ("bus", "Mosquitto MQTT"),
        ("home", f"Home Assistant {_ha_version}"),
        ("agent", "Hermes · Nous Research"),
        ("memory", "SQLite × 4"),
        ("ops", "systemd --user · Docker · Caddy"),
        ("host", "Ryzen 3 PRO 4350G · 15 GB · no GPU"),
    ]
    return {
        "columns": columns,
        "nodes": nodes,
        "edges": [{"src": a, "dst": b} for a, b in edges],
        "stack": [{"k": k, "v": v} for k, v in stack if v],
        "provider": provider,
        "wake": wake,
        "services": svc,
    }


async def status(settings: dict) -> dict:
    svc = await services()
    links = await asyncio.to_thread(station_links)
    stations = {}
    for sid, s in all_stations().items():
        ip = s.adb.split(":")[0] if s.adb else ""
        reachable = await asyncio.to_thread(_tcp, ip, 5555) if ip else False
        stations[sid] = {"label": devices.policy().room_name(s.area), "reachable": reachable,
                         **links.get(sid, {})}
    return {
        "now": datetime.now().isoformat(timespec="seconds"),
        "provider": voice_model(),
        "voice": (store_voice_live() or bot.GEMINI_VOICE) if voice_model() == "gemini" else "realtime",
        "live_model": bot.GEMINI_MODEL.removeprefix("models/") if voice_model() == "gemini" else "gpt-realtime",
        "name": bot.NAME,
        "wake": ",".join(wake_words()),
        "services": svc,
        "stations": stations,
    }
