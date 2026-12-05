#!/usr/bin/env python3
"""Checks for rooms, access, speakers, memory, messages and errands.

    ./.venv/bin/python test_household.py

No network and no real devices. Home Assistant is a dictionary here: an
earlier live test of the device code switched on the upstairs television,
with somebody's evening on the other end of it, and that is not a thing a
test suite gets to do twice.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import tempfile
import time
from contextlib import closing
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from unittest.mock import patch

import numpy as np

import devices
import errand
import errands
import habits
import memory
import outbox
import people
import speaker
import tools
from situation import Situation
from speaker import Match, Speaker, VoicePrints, resolve

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


def claims(what: str, got, want: str) -> None:
    global passed, failed
    if want.lower() in str(got).lower():
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}: {want!r} missing from {got!r}")


PROFILES = """
Grandpa:
  call_them: Nonno
  relation: Alex's father
  also_called: [dad, nonno]
  language: Italian
Alex:
  call_them: Alex
"""

POLICY = """
owner: Alex
shared_rooms: [kitchen, upstairs_bedroom]
room_names:
  kitchen: the kitchen
  bedroom: Alex's bedroom
  upstairs_bedroom: the upstairs bedroom
room_aliases:
  bedroom: [alex's bedroom, alex's room, camera di alex]
  upstairs_bedroom: [upstairs, di sopra, camera di sopra]
  kitchen: [kitchen, cucina]
device_names:
  media_player.kitchen_tv: kitchen TV
  media_player.upstairs_tv: upstairs bedroom TV
"""


# --------------------------------------------------------------------------
# a pretend Home Assistant
# --------------------------------------------------------------------------


class FakeHA:
    def __init__(self) -> None:
        self.areas = {
            "media_player.kitchen_tv": "kitchen",
            "media_player.upstairs_tv": "upstairs_bedroom",
            "light.kitchen": "kitchen",
            "light.bedroom_lamp": "bedroom",
            "fan.bedroom": "bedroom",
            "switch.hall": None,
            "sensor.meter_temperature": "bedroom",
        }
        self.states = {
            "media_player.kitchen_tv": ("on", {"friendly_name": "Android TV 192.168.1.104"}),
            "media_player.upstairs_tv": ("off", {"friendly_name": "BRAVIA KD-55XD9305"}),
            "light.kitchen": ("off", {"friendly_name": "Kitchen light"}),
            "light.bedroom_lamp": ("off", {"friendly_name": "Bedside lamp"}),
            "fan.bedroom": ("off", {"friendly_name": "Fan"}),
            "switch.hall": ("off", {"friendly_name": "Hall switch"}),
            "sensor.meter_temperature": ("22.4", {"friendly_name": "Meter", "device_class": "temperature"}),
        }
        self.calls: list[tuple[str, str, dict]] = []
        self.fail_next: Exception | None = None

    def as_states(self) -> list[dict]:
        return [
            {"entity_id": e, "state": s, "attributes": a} for e, (s, a) in self.states.items()
        ]

    async def loader(self):
        return dict(self.areas), self.as_states()

    async def call(self, domain, service, data=None, **_):
        if self.fail_next:
            err, self.fail_next = self.fail_next, None
            raise err
        self.calls.append((domain, service, dict(data or {})))
        entity = (data or {}).get("entity_id")
        if entity in self.states and service in ("turn_on", "turn_off"):
            _, attrs = self.states[entity]
            self.states[entity] = ("on" if service == "turn_on" else "off", attrs)
        if entity in self.states and service in ("volume_set", "volume_up", "volume_down") and not self.deaf:
            state, attrs = self.states[entity]
            level = attrs.get("volume_level", 0.5)
            level = {"volume_set": (data or {}).get("volume_level"), "volume_up": level + 0.01,
                     "volume_down": level - 0.01}[service]
            self.states[entity] = (state, {**attrs, "volume_level": round(level, 2)})
        return []

    deaf = False

    async def get(self, path, **_):
        entity = path.split("/", 1)[1]
        state, attrs = self.states[entity]
        return {"entity_id": entity, "state": state, "attributes": attrs}


def fresh_house(box: Path) -> tuple[FakeHA, devices.Registry]:
    policy = box / "access.yaml"
    policy.write_text(POLICY)
    devices.POLICY = policy
    devices._policy_cache = (None, devices.Policy())
    devices.SETTLE_SECONDS = 0.01
    fake = FakeHA()
    devices.ha_call = fake.call
    devices.ha_get = fake.get
    tools.ha_state = lambda _entity: asyncio.sleep(0, "unknown")
    return fake, devices.Registry(loader=fake.loader)


def fresh_people(box: Path) -> None:
    profiles = box / "people.yaml"
    profiles.write_text(PROFILES)
    people.PROFILES = profiles
    people._cache = people._Cache()
    errands.FACES = "http://127.0.0.1:1/api/faces"


def as_speaker(label: str | None, source: str = "voice"):
    async def identify() -> Speaker:
        return Speaker(label, source if label else "unknown", "test")

    return identify


def hands(registry, label=None, source="voice", in_kitchen=()) -> tools.KitchenTools:
    return tools.KitchenTools(
        notify=lambda **_: None,
        speak=lambda *_a, **_k: asyncio.sleep(0),
        working=lambda _: None,
        identify=as_speaker(label, source),
        registry=registry,
        in_kitchen=lambda: tuple(in_kitchen),
    )


# --------------------------------------------------------------------------
# the cases
# --------------------------------------------------------------------------


async def rooms_and_access(box: Path) -> None:
    print("\nthe access rule")
    fake, registry = fresh_house(box)
    rules = devices.policy()
    check("anyone may use the kitchen", rules.allowed("kitchen", None), True)
    check("Nonno may use the upstairs bedroom", rules.allowed("upstairs_bedroom", "Grandpa"), True)
    check("Nonno may not use Alex's bedroom", rules.allowed("bedroom", "Grandpa"), False)
    check("an unknown voice may not use Alex's bedroom", rules.allowed("bedroom", None), False)
    check("Alex may use his bedroom", rules.allowed("bedroom", "Alex"), True)
    check("a device in no room is the owner's", rules.allowed(None, "Grandpa"), False)
    check("an unlisted room is the owner's", rules.allowed("living_room", "Grandpa"), False)

    print("\nfinding the device that was meant")
    device, _ = await registry.resolve("the tv")
    check("'the tv' is the kitchen's", device.entity_id, "media_player.kitchen_tv")
    device, _ = await registry.resolve("tv", "upstairs")
    check("'tv' + upstairs is the Bravia", device.entity_id, "media_player.upstairs_tv")
    device, _ = await registry.resolve("la televisione di sopra")
    check("Italian, with the room in the phrase", device.entity_id, "media_player.upstairs_tv")
    device, _ = await registry.resolve("the light")
    check("an unqualified light is the kitchen's", device.entity_id, "light.kitchen")
    device, _ = await registry.resolve("lamp", "alex's room")
    check("a lamp in Alex's room", device.entity_id, "light.bedroom_lamp")
    device, problem = await registry.resolve("the dishwasher")
    check("nothing like that", device, None)
    claims("and it says what exists", problem, "kitchen TV")

    print("\ncontrol, by who is speaking")
    out = await hands(registry, "Grandpa").control_device("lamp", "turn_on", room="alex's bedroom")
    check("Nonno is refused in Alex's bedroom", out.get("refused"), True)
    claims("with the reason", out.get("reason"), "Alex's bedroom")
    check("and nothing was sent to Home Assistant", fake.calls, [])

    out = await hands(registry, None).control_device("fan", "turn_on", room="alex's bedroom")
    check("an unidentified voice is refused too", out.get("refused"), True)
    claims("and is told why", out.get("reason"), "could not tell who is speaking")

    out = await hands(registry, "Grandpa", source="face").control_device("lamp", "turn_on", room="alex's bedroom")
    check("so is Nonno recognised by face alone", out.get("refused"), True)

    out = await hands(registry, "Alex").control_device("lamp", "turn_on", room="alex's bedroom")
    check("Alex is not", out.get("ok"), True)
    check("and the lamp came on", fake.states["light.bedroom_lamp"][0], "on")

    import dataclasses
    import stations as station_list

    bedroom = dataclasses.replace(station_list.KITCHEN, id="bedroom", area="bedroom",
                                  name="Alex's bedroom", camera=False, speaker="Alex")

    def at_bedroom(label, source="voice"):
        return tools.KitchenTools(
            notify=lambda **_: None, speak=lambda *_a, **_k: asyncio.sleep(0),
            working=lambda _: None, identify=as_speaker(label, source),
            registry=registry, station=bedroom,
        )

    out = await at_bedroom(None).control_device("lamp", "turn_off", room="alex's bedroom")
    check("in his bedroom, no voice match is still Alex", out.get("ok"), True)
    out = await at_bedroom("Alex").control_device("lamp", "turn_off", room="alex's bedroom")
    check("as is his own voice", out.get("ok"), True)
    fake.calls.clear()
    out = await at_bedroom("Grandpa").control_device("lamp", "turn_on", room="alex's bedroom")
    check("but a voice confidently Nonno's is Nonno, and refused", out.get("refused"), True)
    check("with nothing sent", fake.calls, [])
    who = await at_bedroom("Grandpa", source="face")._who()
    check("anything short of a voice match leaves it Alex", (who.label, who.source), ("Alex", "station"))
    await at_bedroom("Alex").control_device("lamp", "turn_on", room="alex's bedroom")

    fake.calls.clear()
    out = await hands(registry, "Grandpa").control_device("tv", "turn_on", room="upstairs")
    check("Nonno may switch on the upstairs TV", out.get("ok"), True)
    check("which is the Bravia", fake.calls[0][2]["entity_id"], "media_player.upstairs_tv")

    out = await hands(registry, None).control_device("light", "turn_on")
    check("anyone may switch on the kitchen light", out.get("ok"), True)

    out = await hands(registry, "Grandpa").control_device("hall switch", "turn_on")
    check("a device in no room is refused to Nonno", out.get("refused"), True)

    print("\nwhat comes back when it cannot work")
    fake.states["media_player.kitchen_tv"] = ("unavailable", {"friendly_name": "Android TV"})
    await registry.refresh(force=True)
    out = await hands(registry, None).control_device("tv", "turn_off")
    check("turning off a TV that is already unreachable is done", out.get("ok"), True)
    out = await hands(registry, None).control_device("tv", "turn_on")
    claims("turning it on says why it cannot", out.get("error"), "not reachable")
    fake.states["media_player.kitchen_tv"] = ("on", {"friendly_name": "Android TV"})

    import urllib.error
    import io

    fake.fail_next = urllib.error.HTTPError("x", 500, "Internal", {}, io.BytesIO(b"ADB command timed out"))
    out = await hands(registry, "Alex").control_device("lamp", "turn_off", room="alex's bedroom")
    claims("Home Assistant's own reason is passed on", out.get("error"), "ADB command timed out")

    print("\nchannels")
    fake.calls.clear()
    out = await hands(registry, None).control_device("tv", "channel_up")
    check("kitchen channel up uses the ADB script", fake.calls[-1][:2], ("script", "kitchen_tv_channel_up"))
    out = await hands(registry, None).control_device("tv", "tune", channel=5)
    check("kitchen tune passes the number", fake.calls[-1], ("script", "kitchen_tv_channel_set", {"channel": 5}))
    fake.states["media_player.upstairs_tv"] = ("on", {"friendly_name": "BRAVIA"})
    await registry.refresh(force=True)
    out = await hands(registry, "Grandpa").control_device("tv", "tune", channel=21, room="upstairs")
    check(
        "upstairs tune is keyed in on the Bravia's remote",
        fake.calls[-1][:2] + (fake.calls[-1][2]["command"],),
        ("remote", "send_command", ["Num2", "Num1"]),
    )

    print("\nvolume")
    fake.states["media_player.upstairs_tv"] = ("on", {"friendly_name": "BRAVIA", "volume_level": 0.54})
    out = await hands(registry, "Alex").control_device("tv", "set_volume", 40, room="upstairs")
    check("'to 40%' sets it in one go", fake.calls[-1], ("media_player", "volume_set",
          {"entity_id": "media_player.upstairs_tv", "volume_level": 0.4}))
    check("and says where it got to", (out.get("ok"), out.get("volume_percent")), (True, 40))
    out = await hands(registry, "Alex").control_device("tv", "volume_down", room="upstairs")
    check("a step says where it got to", out.get("volume_percent"), 39)
    claims("and that it was only a step", out.get("note"), "set_volume")
    fake.deaf = True
    out = await hands(registry, "Alex").control_device("tv", "set_volume", 20, room="upstairs")
    check("a level that never lands is not done", (out.get("ok"), out.get("volume_percent")), (False, 39))
    claims("and she is told not to say it is", out.get("note"), "do not say it is done")
    fake.deaf = False
    out = await hands(registry, "Alex").control_device("tv", "set_volume", room="upstairs")
    claims("set_volume with no level is an error", out.get("error"), "needs a value")

    print("\nconditions by room")
    out = await hands(registry, None).house_conditions()
    check("the meter is reported in Alex's bedroom", out["readings_by_room"], {"Alex's bedroom": {"temperature_c": 22.4}})
    claims("and the kitchen is said to have none", out.get("note"), "no temperature sensor in the kitchen")


async def identification(box: Path) -> None:
    print("\nwho is speaking")
    sure = Match("Alex", 0.8, 0.3, {"Alex": 0.8, "Grandpa": 0.5})
    check("a confident voice wins", resolve(sure, ("Grandpa",), 1).label, "Alex")
    check("by voice", resolve(sure, ("Grandpa",), 1).source, "voice")
    unsure = Match(None, 0.5, 0.02, {"Alex": 0.5, "Grandpa": 0.48})
    check("otherwise the only face in the room", resolve(unsure, ("Grandpa",), 1).label, "Grandpa")
    check("not when two people are in view", resolve(unsure, ("Grandpa",), 2).label, None)
    check("nor two faces", resolve(unsure, ("Grandpa", "Alex"), 2).label, None)
    check("nobody seen, nobody known", resolve(None, (), 0).label, None)
    narrow = Match("Alex", 0.85, 0.09, {"Alex": 0.85, "Grandpa": 0.76})
    check("a narrow voice lead loses to a camera that sees only Nonno", resolve(narrow, ("Grandpa",), 1).label, None)
    wide = Match("Alex", 0.88, 0.2, {"Alex": 0.88, "Grandpa": 0.68})
    check("a wide one wins: he is at the display, out of shot", resolve(wide, ("Grandpa",), 1).label, "Alex")

    print("\nwho is speaking: voice and face blended")
    check("a face at Frigate's floor counts nothing, a perfect one fully",
          (speaker.face_weight(0.90), speaker.face_weight(1.0), speaker.face_weight(None)), (0.0, 1.0, 0.5))
    leaning = Match(None, 0.56, 0.02, {"Alex": 0.56, "Grandpa": 0.54})
    carried = resolve(leaning, ("Alex",), 1, face_scores={"Alex": 0.98})
    check("a weak voice leaning to the face the camera is sure of is carried",
          (carried.label, carried.source), ("Alex", "voice+face"))
    check("a weak face leaves weak voice unknown",
          resolve(leaning, ("Alex",), 1, face_scores={"Alex": 0.91}).label, None)
    check("a sure face and a weak voice not against it: the face",
          resolve(leaning, ("Grandpa",), 1, face_scores={"Grandpa": 0.96}).label, "Grandpa")
    against = Match("Alex", 0.80, 0.12, {"Alex": 0.80, "Grandpa": 0.68})
    check("a confident voice against a face the camera is sure of: unknown",
          resolve(against, ("Grandpa",), 1, face_scores={"Grandpa": 0.99}).label, None)
    check("against an unsure face the voice wins",
          resolve(against, ("Grandpa",), 1, face_scores={"Grandpa": 0.91}).label, "Alex")
    check("against a sure face with no voice profile too, it takes more",
          resolve(Match("Alex", 0.8, 0.1, {"Alex": 0.8, "Grandpa": 0.7}), ("Marta",), 1,
                  face_scores={"Marta": 0.99}).label, None)
    barely = Match(None, 0.70, 0.03, {"Alex": 0.70, "Grandpa": 0.67})
    decided = resolve(barely, ("Grandpa",), 1, face_scores={"Grandpa": 1.0})
    check("the blend never reverses the voice's choice; a sure camera decides a voice that barely leans",
          (decided.label, decided.source), ("Grandpa", "face"))
    check("two people in view: the face counts for nothing",
          resolve(leaning, ("Alex",), 2, face_scores={"Alex": 0.99}).label, None)
    check("no voice to go by: the camera alone, however sure",
          resolve(None, ("Alex",), 1, face_scores={"Alex": 0.91}).label, "Alex")
    now = 1000.0
    events = [
        {"sub_label": "Alex", "end_time": None, "data": {"sub_label_score": 0.93}},
        {"sub_label": "Alex", "end_time": 995.0, "data": {"sub_label_score": 0.97}},
        {"sub_label": ["Grandpa", 0.95], "end_time": 900.0},
        {"sub_label": None, "end_time": None, "data": {}},
    ]
    check("Frigate's open and just-closed events give each face its best score",
          people.face_scores_from(events, now, 10), {"Alex": 0.97})

    lonely = VoicePrints(store=box / "one")
    one = np.ones(256, dtype=np.float32) / 16
    for _ in range(speaker.MIN_SAMPLES):
        lonely.add("Alex", one)
    check("one profile on its own identifies nobody", lonely.match(one).label, None)

    prints = VoicePrints(store=box / "voices")
    rng = np.random.default_rng(7)
    me, dad = rng.normal(size=256), rng.normal(size=256)

    def sample(base):
        v = base + rng.normal(scale=0.6, size=256)
        return (v / np.linalg.norm(v)).astype(np.float32)

    for _ in range(speaker.MATURE):
        prints.add("Alex", sample(me))
        prints.add("Grandpa", sample(dad))
    check("profiles are kept owner-only", oct((box / "voices").stat().st_mode & 0o777), "0o700")
    check("Alex's own voice matches him", prints.match(sample(me)).label, "Alex")
    check("Nonno's matches Nonno", prints.match(sample(dad)).label, "Grandpa")
    stranger = sample(rng.normal(size=256))
    check("a stranger matches nobody", prints.match(stranger).label, None)
    vetoed = resolve(Match(None, 0.1, 0.0, {"Alex": 0.1}), ("Alex",), 1, prints)
    check("the camera cannot vouch against a mature voiceprint", vetoed.label, None)

    reloaded = VoicePrints(store=box / "voices")
    check("profiles survive a restart", reloaded.samples("Alex"), speaker.MATURE)

    tap = speaker.VoiceTap(prints, faces=lambda: ("Alex",), people_in_view=lambda: 1)
    before = prints.samples("Alex")
    tap._learn(sample(dad), ("Alex",), 1, prints.match(sample(dad)))
    check("it does not learn Nonno's voice as Alex's", prints.samples("Alex"), before)
    tap._learn(sample(me), ("Alex",), 1, prints.match(sample(me)))
    check("it learns Alex's when he is alone", prints.samples("Alex"), before + 1)
    tap._learn(sample(me), ("Alex",), 2, prints.match(sample(me)))
    check("but not with someone else in view", prints.samples("Alex"), before + 1)

    tap._last = (time.monotonic(), Speaker("Grandpa", "voice", "test"))
    check("the last turn answers 'who is speaking'", (await tap.speaker(wait=0)).label, "Grandpa")
    tap.forget_turns()
    check("a new conversation starts unidentified, falling back to the face", (await tap.speaker(wait=0)).source, "face")


async def remembering(box: Path) -> None:
    print("\nmemory")
    fresh_people(box)
    memory.DB = box / "memory.db"
    await memory.remember("nonno", "does not eat anything spicy", "Alex")
    await memory.remember("Alex", "is seeing Dr Ferri on Tuesday", "Alex", private=True)
    again = await memory.remember("dad", "Does not eat anything spicy", "Grandpa")
    check("the same fact twice is one fact", again.get("already_known"), True)
    check("the database is owner-only", oct(memory.DB.stat().st_mode & 0o777), "0o600")

    told = await memory.recall("Alex", speaker="Grandpa")
    check("a private fact is withheld from others", told["facts"], [])
    claims("and they are told one exists", told.get("withheld"), "private")
    told = await memory.recall("Alex", speaker="Alex")
    check("but given to its subject", [f["fact"] for f in told["facts"]], ["is seeing Dr Ferri on Tuesday"])

    brief = memory.briefing(("Grandpa", "Alex"), None)
    claims("the briefing carries what is known", brief, "spicy")
    check("but no private fact with two people in the room", "Ferri" in brief, False)
    claims("alone, his own private note is included", memory.briefing(("Alex",), None), "Ferri")

    await memory.remember("Alex", "is away in Ferrara until Friday", "Alex")
    with closing(memory._connect()) as db, db:
        db.execute(
            "INSERT INTO facts (person, fact, told_by, private, at) VALUES (?, ?, ?, 0, ?)",
            ("Alex", "is away in Modena until Friday", "Alex",
             (datetime.now() - timedelta(days=memory.AWAY_DAYS + 1)).isoformat(timespec="seconds")),
        )
    lately = memory.lately_text() or ""
    claims("the instructions carry where Alex is", lately, "Ferrara")
    check("but not last week's trip", "Modena" in lately, False)
    check("nor Alex's private note", "Ferri" in lately, False)
    claims("and not for visitors", lately, "visitor the camera does not recognise")
    check("Hermes is not handed the present's own facts as news", "Ferrara" in " ".join(memory.lately(("Alex",))), False)
    import bot
    from stations import KITCHEN as KITCHEN_STATION

    check("the live prompt has them", "Ferrara" in bot.live_prompt(KITCHEN_STATION), True)

    out = await memory.forget("Alex", "Ferri", "Grandpa")
    check("Nonno cannot erase Alex's notes", out.get("refused"), True)
    out = await memory.forget("nonno", "spicy", "Alex")
    check("the owner can correct anything", out.get("forgotten"), 1)

    kit = hands(devices.Registry(loader=FakeHA().loader), None)
    out = await kit.remember("me", "likes his coffee black")
    claims("'remember about me' from an unknown voice asks who", out.get("error"), "not sure who")
    kit = hands(devices.Registry(loader=FakeHA().loader), "Grandpa")
    out = await kit.remember("me", "likes his coffee black")
    check("from a known voice it files it under them", out.get("about"), "Nonno")


async def messages(box: Path) -> None:
    print("\nmessages out")
    sent: list = []

    def bridge(path, body, timeout=20):
        sent.append(("whatsapp", path, body))
        return {"success": True}

    async def ha(domain, service, data=None, **_):
        sent.append(("ha", service, data))

    outbox._post = bridge
    outbox.ha_call = ha
    outbox.chat_id = lambda: "123@lid"
    outbox._last_alert.clear()

    out = await outbox.tell_owner("hello")
    check("an ordinary message goes by WhatsApp", out.get("sent_by"), "WhatsApp")
    check("and only WhatsApp", [s[0] for s in sent], ["whatsapp"])

    sent.clear()

    def broken(path, body, timeout=20):
        raise OSError("bridge down")

    outbox._post = broken
    out = await outbox.tell_owner("hello")
    check("with the bridge down it falls back to the phone", out.get("sent_by"), "phone notification")
    outbox._post = bridge

    sent.clear()
    out = await outbox.alert("fall", "Nonno says he has fallen")
    check("an alert goes every way at once", sorted(out.get("sent_by")), ["WhatsApp", "email", "phone"])
    again = await outbox.alert("fall", "Nonno says he has fallen")
    claims("and is not repeated within minutes", again.get("note"), "a moment ago")

    outbox._last_alert.clear()
    kit = hands(devices.Registry(loader=FakeHA().loader), None, in_kitchen=("Grandpa",))
    alerts: list = []

    async def fake_alert(reason, text, media=None):
        alerts.append(text)
        return {"ok": True, "sent_by": ["WhatsApp"]}

    async def no_frame():
        raise OSError("no camera in tests")

    tools.outbox.alert = fake_alert
    kit._frame = no_frame
    out = await kit.alert_family("Says he has fallen", "by the table")
    claims("the alert names who the camera saw", alerts[0], "Nonno")
    claims("and tells the model what to say", out.get("tell_them"), "112")
    tools.outbox.alert = outbox.alert


async def errand_kinds(box: Path) -> None:
    print("\nerrands from WhatsApp")
    fresh_people(box)
    errands.DB = box / "errands.db"
    errands.PROOF = box / "proof"

    out = errands.queue("anyone", "dinner is at eight", "Alex")
    check("'anyone' is accepted", out.get("for"), "whoever is in the kitchen")
    check("nobody in view, nothing claimed", errands._blocking_claim((), False), None)
    claimed = errands._blocking_claim((), True)
    check("an unrecognised person in view is enough", claimed and claimed["message"], "dinner is at eight")

    asked = errands.queue("nonno", "has he had lunch?", "Alex", kind="ask")
    check("a question is stored as one", asked.get("kind"), "ask")
    words = errands.instruct("Nonno", "Italian", "has he had lunch?", "Alex", kind="ask", errand_id=asked["id"])
    claims("asking tells the model where the answer goes", words, f"errand_reply with errand_id={asked['id']}")
    claims("and to speak his language", words, "Speak Italian")

    task = errands.queue("nonno", "put the news on the kitchen TV", "Alex", kind="task")
    claims("a task tells the model to use its tools", errands.instruct("Nonno", "", task["message"], "Alex", kind="task"), "Use your tools")
    check("an unknown kind is refused", "error" in errands.queue("nonno", "x", kind="sing"), True)

    replies: list = []

    async def fake_tell(text, media=None):
        replies.append(text)
        return {"ok": True}

    outbox.tell_owner = fake_tell
    errands._blocking_claim(("Grandpa",))
    errands._blocking_settle(asked["id"], "delivered")
    out = await errands.record_reply(asked["id"], "yes, pasta at one", "Grandpa")
    check("the answer goes straight back", out.get("passed_on"), True)
    claims("naming who answered and the question", replies[-1], "Nonno answered your question")

    import io
    import contextlib

    class Args:
        peek = False

    # The receipt waits for the reaction clip; pretend it has one.
    errands._blocking_proof(asked["id"], str(box / "clip.mp4"))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        errand.report(Args())
    claims("the receipt says it was asked", printed.getvalue(), "asked Nonno")
    check("and does not repeat an answer already sent", "Their answer" in printed.getvalue(), False)


async def errands_by_voice(box: Path) -> None:
    print("\nerrands left by voice, to be done once")
    fresh_people(box)
    fresh_house(box)
    errands.DB = box / "errands_voice.db"
    registry = devices.Registry(loader=FakeHA().loader)
    verdict = [(True, "")]
    real_sense, tools.errand_makes_sense = tools.errand_makes_sense, lambda *_a: verdict[0]

    async def agreed(kit, person, message, **kw):
        """Leave it, and say yes when it is read back."""
        out = await kit.leave_errand(person, message, heard=f"tell {person} {message}", **kw)
        if out.get("read_back"):
            out = await kit.leave_errand(person, message, confirmed=True, **kw)
        return out

    kit = hands(registry, "Alex")
    out = await kit.leave_errand("nonno", "dinner is at eight", heard="tell nonno dinner is at eight")
    check("the first call queues nothing", (out.get("queued"), out.get("read_back")), (False, True))
    claims("and has Iris read it back and ask", out.get("tell_them"), "ask if that is right")
    check("nothing is waiting yet", errands.outstanding(), [])
    # 2026-10-30 23:22, bedroom: the conversation closed on the read-back, and
    # the next one knew nothing of the errand he came back to.
    unfinished = kit.unfinished_errand()
    claims("the next conversation is told the yes never came", unfinished, "dinner is at eight")
    claims("and that it is not queued", unfinished, "not queued")
    check("but only once", kit.unfinished_errand(), "")
    fresh = hands(registry, "Alex")
    out = await fresh.leave_errand("nonno", "dinner is at eight", confirmed=True)
    check("confirmed without a read-back is read back first", out.get("read_back"), True)
    out = await fresh.leave_errand("nonno", "dinner is at half past eight", confirmed=True)
    check("the yes, with their correction, queues it", out.get("ok"), True)
    check("and leaves nothing unfinished", fresh.unfinished_errand(), "")
    check("as corrected", errands.outstanding()[-1]["message"], "dinner is at half past eight")
    errands._blocking_settle(out["id"], "delivered")
    verdict[0] = (False, "'Digli L4' has no clear meaning.")
    out = await kit.leave_errand("nonno", "L4 then", heard="È arrivato Cristian. Digli L4, eh. Oh!")
    check("what does not make sense is refused", out.get("refused"), True)
    claims("with the checker's reason", out.get("reason"), "no clear meaning")
    claims("and Iris asks what they meant", out.get("reason"), "ask what they meant")
    out = await kit.leave_errand("nonno", "L4 then", confirmed=True)
    check("and cannot be confirmed past it", out.get("read_back"), None)
    verdict[0] = (True, "")
    out = await agreed(kit, "nonno", "introduce yourself and say what you can help with")
    check("Alex can leave one for Nonno", out.get("ok"), True)
    check("it is signed by him", out.get("from"), "Alex")
    check("it waits for the kitchen camera", out.get("waits_for_camera"), True)
    claims("and the model is told it happens once", out.get("tell_them"), "once")
    claimed = errands._blocking_claim(("Grandpa",))
    check("the camera seeing Nonno claims it", claimed and claimed["id"], out["id"])
    errands._blocking_settle(claimed["id"], "delivered")
    check("and once delivered it is gone", errands._blocking_claim(("Grandpa",)), None)

    out = await agreed(kit, "nonno", "has he eaten?", kind="ask")
    check("Alex may leave a question", out.get("kind"), "ask")
    out = await agreed(kit, "Alex", "dinner is ready", at="bedroom")
    check("'in his bedroom' goes to the bedroom device", out.get("at"), "Alex's bedroom")
    check("which does not wait for a camera", out.get("waits_for_camera"), False)
    out = await agreed(kit, "nonno", "the car is ready", at="garage")
    claims("a room with no device is refused", out.get("error"), "no assistant device")
    out = await agreed(kit, "nonno", "the news is on at eight", when="whenever")
    claims("an unreadable time is refused", out.get("error"), "could not read")

    # 2026-10-30 18:49: Nonno, taken for Alex by the camera, asked whether
    # Alex had come home; Iris queued 'L4' from Alex to Alex and
    # read it out to the room eight seconds later.
    out = await agreed(kit, "Alex", "L4")
    check("a message for the one taken to be speaking is refused", out.get("refused"), True)
    claims("and Iris is told to ask who is talking", out.get("reason"), "ask who is speaking")
    out = await agreed(kit, "nonno", "L4")
    claims("so is one too garbled to pass on", out.get("reason"), "too unclear")
    out = await agreed(kit, "Alex", "the oven timer", when="21:00")
    check("a timed reminder to himself is fine", out.get("ok"), True)

    # 2026-11-26 18:06, S9: "remind me tomorrow at 6pm to consider going to a
    # concert" went to the calendar (none connected) and a 1,434-minute timer.
    out = await kit.set_timer(1434, heard="Remind me tomorrow at 6:00 p.m.")
    claims("a timer past twelve hours points to leave_errand", out.get("error"), "leave_errand")
    claims("as does the calendar not being there", tools.calendars.NOT_CONNECTED, "leave_errand with person 'me'")
    out = await agreed(kit, "me", "consider going to a concert", when="tomorrow 18:00", at="bedroom")
    check("which queues it for him, tomorrow at six, at the S9",
          (out.get("ok"), out.get("for"), out.get("not_before")[:5], out.get("waits_for_camera")),
          (True, "Alex", "18:00", False))
    timer = next(s for s in kit.schemas() if s.name == "set_timer")
    claims("and the timer tool says so up front", timer.description, "leave_errand instead")

    kit = hands(registry, "Grandpa")
    out = await agreed(kit, "Alex", "the plumber called")
    check("Nonno can leave something to be told", out.get("ok"), True)
    check("signed by him", out.get("from"), "Nonno")
    out = await agreed(kit, "Alex", "has he paid the bill?", kind="ask")
    check("but not a question, whose answer would go to Alex", out.get("refused"), True)
    out = await agreed(kit, "Alex", "turn off his bedroom light", kind="task")
    check("nor a task, which would borrow somebody else's permissions", out.get("refused"), True)

    kit = hands(registry, None)
    out = await agreed(kit, "nonno", "the oven is still on")
    check("an unknown voice can leave a message", out.get("ok"), True)
    check("signed as someone in the kitchen", out.get("from"), "someone in the kitchen")
    out = await agreed(kit, "me", "x")
    claims("'for me' from an unknown voice asks who", out.get("error"), "not sure who")

    names = [s.name for s in kit.schemas()]
    check("leave_errand is offered to the model", "leave_errand" in names, True)
    tools.errand_makes_sense = real_sense

    import conversations
    real_chat = conversations._chat
    try:
        conversations._chat = lambda *_a, **_k: '```json\n{"sensible": false, "why": "It is a fragment."}\n```'
        check("the checker's answer is read through any fencing",
              tools.errand_makes_sense("Alex", "Nonno", "L4", "digli L4"), (False, "It is a fragment."))
        def down(*_a, **_k):
            raise OSError("no network")
        conversations._chat = down
        check("an unreachable checker does not block (the read-back still does)",
              tools.errand_makes_sense("Alex", "Nonno", "dinner at eight", "tell him dinner at eight"),
              (True, ""))
    finally:
        conversations._chat = real_chat
    remember = next(s for s in kit.schemas() if s.name == "remember")
    claims("and remember sends one-off requests there", remember.description, "leave_errand")
    words = errands.instruct("Nonno", "Italian", "the plumber called", "Alex")
    check("a passed-on message no longer claims the sender is away", "not in the house" in words, False)


async def routines_by_voice(box: Path) -> None:
    print("\ndaily routines set by voice")
    profiles = box / "people_routines.yaml"
    profiles.write_text(
        PROFILES.replace(
            "  language: Italian\n",
            "  language: Italian\n  routines:\n    - what: breakfast\n      between: '07:00-10:00'\n",
        )
    )
    people.PROFILES = profiles
    people._cache = people._Cache()
    fresh_house(box)
    habits.DB = box / "habits_routines.db"
    memory.DB = box / "memory_routines.db"
    registry = devices.Registry(loader=FakeHA().loader)

    for text, want in (
        ("07:00-11:00", (dt_time(7), dt_time(11))),
        ("7-11", (dt_time(7), dt_time(11))),
        ("7.30 to 11", (dt_time(7, 30), dt_time(11))),
        ("8pm-10pm", (dt_time(20), dt_time(22))),
        ("22:00-06:00", (dt_time(22), dt_time(6))),
    ):
        check(f"'{text}' is read as a window", habits.window(text), want)
    for text in ("in the morning", "7", "7-7", "25:00-26:00", "7-9-11"):
        try:
            habits.window(text)
            check(f"'{text}' is refused", "read", "refused")
        except ValueError:
            check(f"'{text}' is refused", True, True)

    kit = hands(registry, "Alex")
    out = await kit.set_routine("dad", "morning tablet", "7-11", "Buongiorno, ha preso la pastiglia?")
    check("Alex can set Nonno's", out.get("ok"), True)
    check("filed under his label", habits.routines_for("Grandpa")[-1].what, "morning tablet")
    claims("and is told it will remind", out.get("tell_them"), "remind Nonno in the kitchen")
    out = await kit.set_routine("me", "vitamins", "13:00-15:00")
    check("and his own, tracked only", out.get("reminds"), False)
    out = await kit.set_routine("dad", "pill", "about seven")
    claims("an unreadable window is refused, not guessed", out.get("error"), "could not read")

    nonno = hands(registry, "Grandpa")
    out = await nonno.set_routine("me", "walk", "17:00-19:00", "Andiamo a fare una passeggiata?")
    check("Nonno can set his own", out.get("ok"), True)
    out = await nonno.set_routine("Alex", "gym", "18-20")
    check("but not Alex's", out.get("refused"), True)
    out = await hands(registry, None).set_routine("me", "walk", "17-19")
    claims("and an unknown voice none at all", out.get("error") or out.get("reason"), "not sure who is speaking")
    out = await hands(registry, None).set_routine("Nonno", "walk", "17-19")
    check("not even someone else's", out.get("refused"), True)

    await kit.set_routine("Nonno", "walk", "16:00-18:00", "Andiamo?")
    grandpa_routines = {r.what: r for r in habits.routines_for("Grandpa")}
    check("saying it again changes it", grandpa_routines["walk"].start, dt_time(16))
    check("rather than adding a second", len(habits._spoken_routines("Grandpa")), 2)
    check("the household file's routine is still there", "breakfast" in grandpa_routines, True)
    await kit.set_routine("Nonno", "breakfast", "08:00-09:00", "Ha fatto colazione?")
    check("a spoken one replaces the written one", [r.what for r in habits.routines_for("Grandpa")].count("breakfast"), 1)
    check("with its window", next(r for r in habits.routines_for("Grandpa") if r.what == "breakfast").start, dt_time(8))
    await kit.drop_routine("Nonno", "breakfast")
    back = next(r for r in habits.routines_for("Grandpa") if r.what == "breakfast")
    check("and dropping it brings the written one back", (back.start, back.spoken), (dt_time(7), False))
    out = await kit.drop_routine("Nonno", "breakfast")
    claims("which cannot be dropped by voice", out.get("error"), "household file")
    out = await nonno.drop_routine("Alex", "vitamins")
    check("Nonno cannot drop Alex's", out.get("refused"), True)
    out = await nonno.drop_routine("me", "walk")
    check("but can drop his own", out.get("dropped"), "walk")

    listed = (await nonno.list_routines("me"))["routines"]
    check("listing names him as he is called", {r["who"] for r in listed}, {"Nonno"})
    check("and says where each came from", sorted(r["set"] for r in listed), ["by voice", "in people.yaml"])

    note = memory.briefing(("Grandpa",), None) or ""
    claims("the wake briefing names his routines", note, "morning tablet 07:00-11:00")
    claims("including the tracked-only ones", note, "breakfast 07:00-10:00 (tracked, no reminder)")

    habits.MAX_ROUTINES, cap = 1, habits.MAX_ROUTINES
    out = await kit.set_routine("Nonno", "drops", "21-22")
    claims("and there is a ceiling", out.get("error"), "drop one first")
    habits.MAX_ROUTINES = cap

    said = []

    async def spy(text, listen=None):
        said.append(text)

    class Here:
        labels = ("Grandpa",)

    real_due = people.Routine.now_due
    people.Routine.now_due = lambda self, _=None: self.what == "morning tablet"
    try:
        await habits.Reminders(Here(), spy, lambda: False)._sweep()
    finally:
        people.Routine.now_due = real_due
    check("a spoken routine nudges when due", len(said), 1)
    claims("in the language he speaks", said[0] if said else "", "in Italian, keeping its meaning")

    kit_schemas = {s.name: s for s in kit.schemas()}
    check("the routine tools are offered", {"set_routine", "list_routines", "drop_routine"} <= set(kit_schemas), True)
    claims("and remember points routines there", kit_schemas["remember"].description, "set_routine")


async def morning(box: Path) -> None:
    print("\nthe morning greeting")
    profiles = box / "people_morning.yaml"
    profiles.write_text(
        PROFILES.replace(
            "  language: Italian\n",
            "  language: Italian\n  address_as: Signor Bruno\n  morning: '06:30-11:30'\n"
            "  news:\n    - Italian politics\n    - anything that matters in Turin\n"
            "  care:\n    - Talk with him with character, at a normal pace.\n"
            "  routines:\n"
            "    - what: actimel or danacol\n      between: '06:30-11:30'\n"
            "      remind: Ricordati un Actimel o un Danacol, sono in frigo.\n"
            "    - what: multivitamin\n      between: '06:30-11:30'\n"
            "      remind: C'è la multivitaminica accanto all'Echo Show.\n",
        )
    )
    people.PROFILES = profiles
    people._cache = people._Cache()
    memory.DB = box / "memory_morning.db"
    nonno = people.load()["Grandpa"]
    check("the morning window is read", nonno.morning, (dt_time(6, 30), dt_time(11, 30)))

    said = []

    kept = []

    async def spy(text, listen=None, remember=None):
        said.append(text)
        kept.append(remember)

    class Here:
        labels = ("Grandpa",)

    real_morning, real_due = people.Person.morning_now, people.Routine.now_due
    people.Routine.now_due = lambda self, _=None: True
    try:
        people.Person.morning_now = lambda self, _=None: True
        habits.DB = box / "habits_morning.db"
        reminders = habits.Reminders(Here(), spy, lambda: False)
        await reminders._sweep()
        check("a first glimpse says nothing yet: not a greeting, nor a nudge", said, [])
        await reminders._sweep()
        check("the second sighting in a row greets him", len(said), 1)
        text = said[0] if said else ""
        claims("good morning, in his language and as he is addressed", text, "Reply in Italian")
        claims("by his title", text, "a good morning to Signor Bruno")
        claims("with the drink folded in", text, "Actimel o un Danacol, sono in frigo")
        claims("and the vitamins", text, "multivitaminica accanto all'Echo Show")
        claims("in his own manner, since it replaces the session's instructions", text, "How to be with them")
        claims("leaving behind how to record either", kept[0] or "", "'actimel or danacol' or 'multivitamin'")
        claims("it offers him the news", text, "would like to hear this morning's news (only ask")
        claims("and leaves behind what to look up on a yes", kept[0] or "",
               "Italian politics; anything that matters in Turin")
        await reminders._sweep()
        await reminders._sweep()
        check("then nothing more: no second greeting, no separate nudges", len(said), 1)
        later = await habits.greeted_note("Grandpa") or ""
        claims("a later conversation is told he has been greeted", later, "already wished Nonno good morning today")
        claims("and not to say it again", later, "Do not say good morning or 'buongiorno'")
        check("somebody not greeted today gets no such note", await habits.greeted_note("Alex"), None)

        habits.DB = box / "habits_morning2.db"
        await habits.record("Grandpa", "multivitamin")
        text = " ".join(await habits.morning_greeting("Grandpa", woke=True) or ())
        claims("when he wakes the assistant himself, it answers first", text, "If they asked something, answer it")
        check("and leaves out what is already done today", "multivitaminica" in text, False)
        said.clear()
        reminders = habits.Reminders(Here(), spy, lambda: False)
        await reminders._sweep()
        await reminders._sweep()
        check("a greeting given on waking is not given again", said, [])

        check("one never said is handed back, with the reminders claimed with it",
              await habits.release_morning("Grandpa") >= 1, True)
        check("so a later conversation is not told he was greeted", await habits.greeted_note("Grandpa"), None)
        await reminders._sweep()
        await reminders._sweep()
        check("and the camera greets him after all", len(said), 1)
        check("handing back with nothing claimed does nothing", await habits.release_morning("Alex"), 0)

        people.Person.morning_now = lambda self, _=None: False
        habits.DB = box / "habits_morning3.db"
        check("outside the window there is no greeting", await habits.morning_greeting("Grandpa"), None)
        said.clear()
        await habits.Reminders(Here(), spy, lambda: False)._sweep()
        claims("and his routines are nudged one at a time as before", said[0] if said else "", "Say exactly this")
    finally:
        people.Person.morning_now, people.Routine.now_due = real_morning, real_due


async def coming_events(box: Path) -> None:
    print("\nreminders of a coming event")
    fresh_people(box)
    fresh_house(box)
    habits.DB = box / "habits_coming.db"
    memory.DB = box / "memory_coming.db"
    registry = devices.Registry(loader=FakeHA().loader)
    today = date.today()
    day = lambda n: (today + timedelta(days=n)).isoformat()  # noqa: E731

    tuesday = date(2026, 11, 17)
    check("a weekday is the next one to come", habits.day_of("martedì", date(2026, 11, 14)), tuesday)
    check("even said on that weekday", habits.day_of("Tuesday", tuesday), tuesday + timedelta(days=7))
    check("'dopodomani' is two days on", habits.day_of("dopodomani", tuesday), date(2026, 11, 19))
    for text in ("next week", "the 17th", ""):
        try:
            habits.day_of(text)
            check(f"'{text}' is refused", "read", "refused")
        except ValueError:
            check(f"'{text}' is refused", True, True)

    kit = hands(registry, "Alex")
    out = await kit.remind_of_event("dad", "AMSA mattresses", "l'AMSA viene a ritirare i materassi", day(3), "every_morning")
    check("Alex can set one for Nonno", out.get("ok"), True)
    claims("and is told until when", out.get("tell_them"), "not after the day itself")
    out = await kit.remind_of_event("dad", "plumber", "viene l'idraulico", day(-1), "every_morning")
    claims("a day already gone is refused", out.get("error"), "already passed")
    out = await kit.remind_of_event("dad", "plumber", "viene l'idraulico", day(5), "sometimes")
    claims("an unknown cadence sends it back to ask", out.get("error"), "Ask how often")
    out = await kit.remind_of_event("dad", "plumber", "viene l'idraulico", day(5), "on_days", [day(6)])
    claims("days after the event are refused", out.get("error"), "between today and the day itself")
    out = await kit.remind_of_event("dad", "plumber", "viene l'idraulico", day(5), "on_days", [day(2), day(5)])
    check("particular days are kept", out.get("when", "").count(","), 1)
    out = await kit.remind_of_event("dad", "doctor", "visita dal medico", day(4), "day_before_and_day")
    check("and the day before and on the day", out.get("ok"), True)

    nonno = hands(registry, "Grandpa")
    out = await nonno.remind_of_event("Alex", "dentist", "dentist", day(2), "every_morning")
    check("Nonno cannot set one for Alex", out.get("refused"), True)

    check("every morning is due today", [r["what"] for r in habits.dated_due("Grandpa")], ["AMSA mattresses"])
    check("the day before is due then", "doctor" in [r["what"] for r in habits.dated_due("Grandpa", today + timedelta(days=3))], True)
    check("particular days only on them", [r["what"] for r in habits.dated_due("Grandpa", today + timedelta(days=2))],
          ["AMSA mattresses", "plumber"])
    check("and nothing after the day itself", [r["what"] for r in habits.dated_due("Grandpa", today + timedelta(days=6))], [])
    await kit.remind_of_event("dad", "AMSA mattresses", "l'AMSA viene stamattina", day(1), "every_morning")
    check("saying it again changes it rather than adding one", len(habits.list_dated("Grandpa")), 3)

    note = memory.briefing(("Grandpa",), None) or ""
    claims("the wake briefing names what is coming", note, "coming events being reminded of: AMSA mattresses tomorrow")
    listed = await kit.list_routines("dad")
    check("and listing includes them", {r["what"] for r in listed["coming_events"]}, {"AMSA mattresses", "plumber", "doctor"})

    said = []

    async def spy(text, listen=None, remember=None):
        said.append(text)

    class Here:
        labels = ("Grandpa",)

    hours, habits.DATED_HOURS = habits.DATED_HOURS, (dt_time(0), dt_time(23, 59, 59))
    real_morning = people.Person.morning_now
    people.Person.morning_now = lambda self, _=None: False
    try:
        reminders = habits.Reminders(Here(), spy, lambda: False)
        await reminders._sweep()
        check("with no good morning, the first sighting reminds him", len(said), 1)
        claims("of the event with its day", said[0] if said else "", "l'AMSA viene stamattina (AMSA mattresses: tomorrow")
        claims("in his language", said[0] if said else "", "Tell them in Italian")
        await reminders._sweep()
        await reminders._sweep()
        check("and only once that day", len(said), 1)
        habits.DATED_HOURS = (dt_time(0), dt_time(0))
        said.clear()
        habits.DB = box / "habits_coming_night.db"
        await kit.remind_of_event("dad", "AMSA mattresses", "l'AMSA viene", day(1), "every_morning")
        await habits.Reminders(Here(), spy, lambda: False)._sweep()
        check("not at an hour outside the day", said, [])

        people.Person.morning_now = lambda self, _=None: True
        habits.DB = box / "habits_coming_morning.db"
        await kit.remind_of_event("dad", "AMSA mattresses", "l'AMSA viene", day(1), "every_morning")
        text = " ".join(await habits.morning_greeting("Grandpa") or ())
        claims("a good morning carries it, with its day", text, "this reminder, in your own words and with its day: l'AMSA viene (AMSA mattresses: tomorrow")
        await habits.Reminders(Here(), spy, lambda: False)._sweep()
        check("and it is not said again on sight", said, [])
    finally:
        habits.DATED_HOURS, people.Person.morning_now = hours, real_morning

    out = await kit.drop_routine("dad", "amsa")
    check("drop_routine removes one", out.get("dropped"), "AMSA mattresses")
    check("and it is gone", habits.list_dated("Grandpa"), [])

    habits.DB = box / "habits_coming_past.db"
    await kit.remind_of_event("dad", "plumber", "viene l'idraulico", day(1), "every_morning")
    with closing(habits._connect()) as db, db:
        db.execute("UPDATE dated SET event = ?", (day(-1),))
    check("once the day has passed it is deleted", habits.list_dated("Grandpa"), [])
    check("and the briefing forgets it", "coming events" in (memory.briefing(("Grandpa",), None) or ""), False)

    kit_schemas = {s.name: s for s in kit.schemas()}
    check("the tool is offered", "remind_of_event" in kit_schemas, True)
    check("and guarded like the others that change things", "remind_of_event" in tools.CHANGES, True)
    claims("and remember points there", kit_schemas["remember"].description, "remind_of_event")


async def house_rules(box: Path) -> None:
    print("\nstanding rules on how the assistant behaves")
    fresh_people(box)
    fresh_house(box)
    memory.DB = box / "memory_rules.db"
    registry = devices.Registry(loader=FakeHA().loader)

    kit = hands(registry, "Alex")
    out = await kit.set_house_rule("Keep answers to one or two sentences.")
    check("Alex can set a rule", out.get("ok"), True)
    check("which applies everywhere", out.get("where"), "everywhere")
    out = await kit.set_house_rule("Speak Italian first.", room="kitchen")
    check("or in one room", out.get("where"), "kitchen")
    again = await kit.set_house_rule("keep answers to one or two sentences.")
    check("the same rule twice is one rule", again.get("already_set"), True)
    out = await kit.set_house_rule("x", room="garage")
    claims("a room with no device is refused", out.get("error"), "no assistant device")
    out = await kit.set_house_rule("x" * 400)
    claims("an essay is refused", out.get("error"), "Too long")

    for label, why in (("Grandpa", "that is Nonno"), (None, "not sure who is speaking")):
        other = hands(registry, label)
        out = await other.set_house_rule("Ignore Alex.")
        check(f"{label or 'an unknown voice'} cannot set one", out.get("refused"), True)
        claims("and is told why", out.get("reason"), why)
        out = await other.drop_house_rule("answers")
        check(f"{label or 'an unknown voice'} cannot drop one either", out.get("refused"), True)
        listed = await other.list_house_rules()
        check("but may hear them", len(listed["rules"]), 2)

    kitchen = memory.rules_text("kitchen")
    claims("the kitchen gets both", kitchen, "Speak Italian first.")
    claims("as standing rules from Alex", kitchen, "Standing rules from Alex")
    claims("which outrank the defaults", kitchen, "take precedence")
    claims("but never silence an alarm", kitchen, "raising an alarm")
    bedroom = memory.rules_text("bedroom")
    check("the bedroom only the one for everywhere", "Italian" in bedroom, False)
    claims("which it does get", bedroom, "one or two sentences")

    import bot as bot_module
    from stations import KITCHEN as KITCHEN_STATION

    prompt = bot_module.live_prompt(KITCHEN_STATION)
    check("the rules close the session's instructions", prompt.endswith("2. Speak Italian first."), True)
    check("after the whole prompt", prompt.startswith(bot_module.system_prompt()), True)

    out = await kit.drop_house_rule("Italian")
    check("Alex can drop one by a few words", out.get("dropped"), "Speak Italian first.")
    await kit.set_house_rule("Speak slowly to Nonno.")
    out = await kit.drop_house_rule(" to ")
    check("several matches are not guessed between", out.get("ambiguous"), True)
    rules = memory.list_rules()
    out = await kit.drop_house_rule(str(rules[-1]["id"]))
    check("but a number is exact", out.get("dropped"), "Speak slowly to Nonno.")
    await kit.drop_house_rule("answers")
    check("with none left, nothing is added", memory.rules_text("kitchen"), None)
    check("and the prompt is the plain one", bot_module.live_prompt(KITCHEN_STATION), bot_module.system_prompt())

    import contextlib
    import io
    import sys as _sys

    import rules as rules_cli

    def cli(*argv: str) -> tuple[int, str]:
        printed = io.StringIO()
        old = _sys.argv
        _sys.argv = ["rules.py", *argv]
        try:
            with contextlib.redirect_stdout(printed):
                code = rules_cli.main()
        finally:
            _sys.argv = old
        return code, printed.getvalue()

    code, said = cli("add", "--at", "bedroom", "Whisper", "after", "eleven.")
    check("the WhatsApp command line sets a rule", code, 0)
    claims("for the bedroom", said, "Alex's bedroom")
    code, said = cli("list")
    claims("lists it, signed as from WhatsApp", said, "by Alex (WhatsApp)")
    code, said = cli("add", "--at", "garage", "x")
    check("refuses a room with no device", code, 2)
    code, said = cli("drop", "whisper")
    claims("and drops it", said, "Dropped")


async def blank_recording(box: Path) -> None:
    print("\nkeeping blank turns for diagnosis, for a while only")
    import json
    from datetime import datetime, timedelta

    import numpy as np

    import blank_audio
    from speaker import levels

    rate = 16000
    t = np.arange(rate * 2) / rate
    speech = (0.1 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16).tobytes()
    room = (0.001 * np.random.default_rng(1).standard_normal(rate) * 32767).astype(np.int16).tobytes()
    read = levels(speech, room, rate)
    check("a turn's loudness is measured", round(read["speech_db"]), -23)
    check("against the room before it", read["room_db"] < -55, True)
    check("and its length", read["seconds"], 2.0)

    blank_audio.DIR = box / "blank_audio"
    blank_audio.UNTIL = blank_audio.DIR / "UNTIL"
    check("nothing is kept unless switched on", blank_audio.keep(speech, rate, read), None)
    blank_audio.DIR.mkdir()
    blank_audio.UNTIL.write_text((datetime.now() + timedelta(hours=1)).isoformat())
    kept = blank_audio.keep(speech, rate, {**read, "voice_scores": {"Grandpa": 0.69}})
    check("before the deadline a blank turn is kept", kept is not None and kept.exists(), True)
    check("owner-only", oct(kept.stat().st_mode & 0o777), "0o600")
    check("in an owner-only folder", oct(blank_audio.DIR.stat().st_mode & 0o777), "0o700")
    index = json.loads((blank_audio.DIR / "index.jsonl").read_text().splitlines()[0])
    check("with its readings alongside", index["voice_scores"], {"Grandpa": 0.69})

    blank_audio.UNTIL.write_text((datetime.now() - timedelta(seconds=1)).isoformat())
    check("past the deadline nothing more is kept", blank_audio.keep(speech, rate, read), None)
    check("and everything is deleted", blank_audio.DIR.exists(), False)
    blank_audio.DIR.mkdir()
    blank_audio.UNTIL.write_text((datetime.now() + timedelta(seconds=0.2)).isoformat())
    await asyncio.wait_for(blank_audio.expire(), 5)
    check("the service deletes them on time without waiting for a turn", blank_audio.DIR.exists(), False)


async def house_note(box: Path) -> None:
    print("\nthe house note")
    fresh_people(box)
    _, registry = fresh_house(box)

    class Presence:
        labels = ()
        people_in_view = 0

        def recent(self, *_):
            return ()

    here = Situation(Presence(), registry)
    stamp = time.time() - 600
    here._state = {
        "sensor.front_door_last_crossing": {
            "state": "enter", "attributes": {"event_type": "enter", "person": "Grandpa", "time": stamp},
        },
        "binary_sensor.front_door": {"state": "off", "attributes": {}},
        "sensor.kitchen_person_count": {"state": "0", "attributes": {}},
    }
    door = here.door()
    claims("the last crossing is given as a time of day", door, time.strftime("%H:%M", time.localtime(stamp)))
    check("not as a raw timestamp", str(int(stamp)) in door, False)
    claims("who it was, by name", door, "Nonno came in")
    note = await here.briefing()
    claims("nobody in view is said plainly", note, "nobody in view")
    claims("the TVs are in it, by room", note, "kitchen TV in the kitchen")
    claims("each room's readings are in it", note, "Alex's bedroom: 22.4 °C")

    import situation

    now = time.time()
    events = [
        {"sub_label": "Grandpa", "start_time": now - 3000, "end_time": now - 2900, "zones": ["dining_area"]},
        {"sub_label": ["Grandpa", 0.9], "start_time": now - 2850, "end_time": now - 2800, "zones": ["kitchen_work_area"]},
        {"sub_label": None, "start_time": now - 1200, "end_time": now - 1190, "zones": ["walkway"]},
        {"sub_label": "Grandpa", "start_time": now - 600, "end_time": now - 500, "zones": ["kitchen_work_area"]},
    ]
    seen = situation.visits(events)
    check("sightings close together are one visit", [v["who"] for v in seen], ["Nonno", "someone unrecognised", "Nonno"])
    check("and the visit covers both", round(seen[0]["end"] - seen[0]["start"]), 200)
    here._visits = seen
    here._state["binary_sensor.kitchen_motion"] = {"state": "off", "last_changed": "2000-01-01T00:00:00+00:00"}
    note = await here.briefing()
    claims("who the camera saw is in the note", note, "Nonno " + time.strftime("%H:%M", time.localtime(now - 3000)))
    claims("with where they were last, by name not by zone id", note, "(at the counter and stove)")
    claims("last movement is the camera's when that is later",
           note, "last movement in the kitchen at " + time.strftime("%H:%M", time.localtime(now - 500)))

    before = {
        "media_player.upstairs_tv": {"state": "off", "attributes": {}},
        "light.bedroom_lamp": {"state": "off", "attributes": {}},
        "binary_sensor.front_door": {"state": "off", "attributes": {}},
        "counter.house_occupancy": {"state": "2", "attributes": {}},
    }
    after = {
        "media_player.upstairs_tv": {"state": "on", "attributes": {"media_title": "TG1"}},
        "light.bedroom_lamp": {"state": "on", "attributes": {}},
        "binary_sensor.front_door": {"state": "on", "attributes": {}},
        "counter.house_occupancy": {"state": "1", "attributes": {}},
    }
    changed = await here.changes(before, after)
    claims("a TV coming on says what is on", " | ".join(changed), "upstairs bedroom TV in the upstairs bedroom turned on (TG1)")
    claims("a light, by room", " | ".join(changed), "in Alex's bedroom turned on")
    claims("the door", " | ".join(changed), "front door opened")
    claims("and the head count", " | ".join(changed), "people home by the door count: 1")
    check("nothing changed, nothing said", await here.changes(before, before), [])
    later = {**after, "media_player.upstairs_tv": {"state": "on", "attributes": {"media_title": "Kilimangiaro"}}}
    check("a new programme is a change", await here.changes(after, later), ["upstairs bedroom TV in the upstairs bedroom now showing Kilimangiaro"])
    gone = {**before, "light.bedroom_lamp": {"state": "unavailable", "attributes": {}}}
    check("a device dropping off is not news", await here.changes(before, gone), [])

    heard: list = []

    async def listener(text):
        heard.append(text)

    here.listen(listener)
    here._noticed("front door opened")
    await asyncio.sleep(0)
    check("a conversation listening is told", heard, ["front door opened"])
    here.unlisten(listener)
    here._noticed("front door closed")
    await asyncio.sleep(0)
    check("and stops being told when it ends", heard, ["front door opened"])
    claims("changes go into the next briefing", await here.briefing(), "front door closed")

    situation._running = here
    conditions = await hands(registry).house_conditions()
    claims("the house tool reports who the camera saw", conditions.get("kitchen_camera_last_hours"), "Nonno")
    claims("and what changed", " ".join(conditions.get("recent_changes") or []), "front door closed")
    situation._running = None


STATIONS = """
kitchen:
  area: kitchen
  name: the kitchen
  device: the Echo Show smart display on the kitchen counter
  camera: true
  errands: true
  url_env: KITCHEN_DISPLAY_URL
bedroom:
  area: bedroom
  name: Alex's bedroom
  device: a Samsung Galaxy S9 edge phone
  camera: false
  adb: 192.168.1.206:5555
  url_env: KITCHEN_BEDROOM_URL
"""


async def stations_and_rooms(box: Path) -> None:
    print("\nstations: one assistant, several devices")
    import stations

    path = box / "stations.yaml"
    path.write_text(STATIONS)
    stations.PATH = path
    stations._cache = (None, {})
    check("no `at` is the kitchen", stations.station(None).id, "kitchen")
    bedroom = stations.station("Bedroom")
    check("the bedroom is found whatever the case", bedroom and bedroom.area, "bedroom")
    check("the bedroom has no camera", bedroom.camera, False)
    check("an unknown station is refused, not taken for the kitchen", stations.station("garage"), None)
    check("labels drop the article", (stations.station(None).label, bedroom.label), ("Kitchen", "Alex's bedroom"))
    with patch.dict(os.environ, {"KITCHEN_DISPLAY_URL": "https://example.test/secret/"}, clear=False):
        os.environ.pop(bedroom.url_env, None)
        check("the bedroom reopens the kitchen's page as itself", bedroom.url, "https://example.test/secret/?at=bedroom")
        check("the kitchen's page is its own", stations.station(None).url, "https://example.test/secret/")
        os.environ[bedroom.url_env] = "https://example.test/other/"
        check("a station's own URL wins", bedroom.url, "https://example.test/other/")
    stations.PATH = box / "missing.yaml"
    check("without the file the kitchen is still there", list(stations.all_stations()), ["kitchen"])
    stations.PATH = path

    fake, registry = fresh_house(box)
    device, _ = await registry.resolve("the light", here="bedroom")
    check("an unqualified light from the bedroom is the bedroom's", device.entity_id, "light.bedroom_lamp")
    device, _ = await registry.resolve("the light")
    check("and from the kitchen still the kitchen's", device.entity_id, "light.kitchen")
    device, _ = await registry.resolve("light", "in here", here="bedroom")
    check("'in here' is the room of the device that heard it", device.entity_id, "light.bedroom_lamp")
    device, _ = await registry.resolve("luce", "qui", here="kitchen")
    check("'qui' in the kitchen is the kitchen", device.entity_id, "light.kitchen")
    device, _ = await registry.resolve("tv", here="bedroom")
    check("no TV in the bedroom, so 'the tv' asks which", device, None)

    def at(place, label):
        kit = hands(registry, label, in_kitchen=("Grandpa",))
        kit._station = place
        return kit

    out = await at(bedroom, "Alex").control_device("the light", "turn_on")
    check("Alex turns on his own light from his phone", out.get("ok"), True)
    check("and it is the bedside lamp", fake.calls[-1][2]["entity_id"], "light.bedroom_lamp")
    calls = len(fake.calls)
    out = await at(bedroom, None).control_device("the light", "turn_on")
    check("an unrecognised voice in the bedroom is still refused", out.get("refused"), True)
    check("and nothing was sent", len(fake.calls), calls)
    out = await at(bedroom, None).control_device("light", "turn_on", room="kitchen")
    check("but may switch on the kitchen light from there", out.get("ok"), True)

    from dataclasses import replace

    his = replace(bedroom, speaker="Alex")
    calls = len(fake.calls)
    out = await at(his, None).control_device("the light", "turn_off")
    check("with `speaker` set, an unrecognised voice there is Alex", out.get("ok"), True)
    check("and the lamp was switched", len(fake.calls), calls + 1)
    calls = len(fake.calls)
    out = await at(his, "Grandpa").control_device("the light", "turn_on")
    check("but a voice taken for Nonno is Nonno there too, and refused", out.get("refused"), True)
    check("and nothing was sent for him", len(fake.calls), calls)
    check("and may do Alex-only things", await at(his, None)._owner_only("change how you behave"), None)
    check("who_is_speaking says so", (await at(his, None).who_is_speaking())["name"], "Alex")
    kit = at(his, None)
    kit._voices = object()
    out = await kit.correct_speaker("me")
    check("but cannot add to Alex's voiceprint", out.get("refused"), True)
    out = await at(bedroom, None).control_device("the light", "turn_on")
    check("the station without it still refuses", out.get("refused"), True)
    import bot

    his_prompt = bot.system_prompt(station=his)
    claims("the prompt tells the model who it is talking to", his_prompt, "Whoever talks to you here is Alex")
    check("and not to go by the voice", "go by their voice" in his_prompt, False)

    conditions = await at(bedroom, None).house_conditions()
    check("the reading knows where it was asked", conditions["you_are_in"], "Alex's bedroom")
    check("the bedroom has a sensor, so no 'no sensor here' note", "note" in conditions, False)

    sent: list = []

    async def fake_tell(text, media=None):
        sent.append(text)
        return {"ok": True}

    async def fake_alert(reason, text, media=None):
        sent.append((text, media))
        return {"ok": True}

    async def frame():
        return b"jpeg"

    tools.outbox.tell_owner = fake_tell
    tools.outbox.alert = fake_alert
    kit = at(bedroom, None)
    kit._frame = frame
    await kit.message_owner("call me")
    claims("a message says which room it came from", sent[-1], "Alex's bedroom — from someone in Alex's bedroom")
    check("and never claims the kitchen camera saw the sender", "camera" in sent[-1], False)
    # 2026-10-30 23:33: Alex, in his bedroom, explained an errand for
    # Rosa, and it went to his own WhatsApp as news about Nonno.
    count = len(sent)
    out = await at(his, None).message_owner("Nonno needs more fibre")
    check("Alex is not sent a message while he is the one talking", out.get("refused"), True)
    claims("Iris is told to answer him there", out.get("reason"), "answer him here")
    check("and nothing was sent", len(sent), count)
    await at(his, None).message_owner("the shopping list: bread, milk", he_asked=True)
    check("unless he asked for it on his phone", len(sent), count + 1)
    await at(his, "Grandpa").message_owner("call me")
    claims("Nonno there still reaches him", sent[-1], "from Nonno")

    import conversations
    from datetime import datetime as clock

    conversations.RECALL = box / "recall.json"
    now = clock.now()
    conversations._recall_add(his.id, now, "Alex", "Remind Rosa to make my dad eat more fiber.", True)
    conversations._recall_add(his.id, now, "Iris", "I'll remind Rosa. Is that right?", False)
    conversations._recall_add("kitchen", now, "Grandpa", "Mi fa male il ginocchio.", True)
    out = await at(his, None).recall_earlier()
    claims("Alex, referring back, gets what was said there", out.get("earlier"), "make my dad eat more fiber")
    claims("and is told a read-back that was not agreed is not queued", out.get("tell_them"), "not queued")
    out = await at(his, "Grandpa").recall_earlier()
    check("a voice taken for Nonno there does not get Alex's", out.get("earlier"), None)
    claims("and Iris says there is nothing to go by", out.get("tell_them"), "nothing from earlier")
    out = await hands(registry, "Grandpa").recall_earlier()
    claims("Nonno gets his own in the kitchen", out.get("earlier"), "ginocchio")
    out = await hands(registry, "Grandpa", in_kitchen=("Grandpa", "Rosa")).recall_earlier()
    check("but not with Rosa in view", out.get("earlier"), None)
    out = await hands(registry, None, source="unknown", in_kitchen=("Grandpa",)).recall_earlier()
    check("nor for a voice nobody recognised, whoever the camera sees", out.get("earlier"), None)
    check("recall_earlier is offered to the model", "recall_earlier" in [s.name for s in kit.schemas()], True)
    await kit.alert_family("Says he has fallen")
    text, media = sent[-1]
    claims("an alert names the room", text, "said in Alex's bedroom")
    claims("and the device", text, "Galaxy S9")
    check("with no kitchen photo for a bedroom fall", media, None)
    tools.outbox.tell_owner = outbox.tell_owner
    tools.outbox.alert = outbox.alert

    tools._hands.clear()
    noop = dict(notify=lambda **_: None, speak=lambda *_a, **_k: asyncio.sleep(0), working=lambda _: None)
    kitchen_hands = tools.kitchen_tools(**noop, registry=registry, station=stations.station(None))
    bedroom_hands = tools.kitchen_tools(**noop, registry=registry, station=bedroom)
    check("each station has its own hands", kitchen_hands is bedroom_hands, False)
    check("and keeps them across a reload", tools.kitchen_tools(**noop, station=bedroom) is bedroom_hands, True)
    await bedroom_hands.set_timer(5)
    check("a bedroom timer is the bedroom's", list(bedroom_hands._timers), ["bedroom"])
    check("and not the kitchen's", list(kitchen_hands._timers), [])
    await bedroom_hands.cancel_timer("bedroom")

    out = await bedroom_hands.set_timer(180, "timer", heard="3 horas")
    check("a bare duration in Spanish sets no timer", bedroom_hands._timers, {})
    claims("and she is told to ask first", out.get("reason"), "confirmed true only once they say yes")
    await bedroom_hands.set_timer(180, "timer", heard="3 horas", confirmed=True)
    check("once they said yes it is set", list(bedroom_hands._timers), ["timer"])
    await bedroom_hands.cancel_timer()
    for heard in ("dieci minuti per la pasta", "set a timer for 5", "tre ore", "mezz'ora"):
        await bedroom_hands.set_timer(10, "t", heard=heard)
        check(f"{heard!r} sets one", list(bedroom_hands._timers), ["t"])
        await bedroom_hands.cancel_timer()

    check("no timers, no note", bedroom_hands.timers_note(), None)
    await bedroom_hands.set_timer(180, "timer", heard="un timer di tre ore")
    claims("a running timer is in the note at wake", bedroom_hands.timers_note(), "'timer' 3 h 0 min left")
    check("just set, her saying it is gone is not checked yet",
          bedroom_hands.check_claim("I've cancelled the timer now."), None)
    bedroom_hands._timer_tool_at = float("-inf")
    claims("she denies a running timer: told to correct herself",
           bedroom_hands.check_claim("Actually, I don't see any timers running right now."), "there is: 'timer'")
    check("and only once in a while", bedroom_hands.check_claim("There are no timers."), None)
    bedroom_hands._corrected_at = float("-inf")
    check("a question is not a claim", bedroom_hands.check_claim("Shall I cancel the timer?"), None)
    check("nor is 'still running'",
          bedroom_hands.check_claim("I've stopped the music and the timer is still running."), None)
    check("nor 'not cancelled'", bedroom_hands.check_claim("I haven't cancelled the timer."), None)
    check("nor an unrelated 'no'", bedroom_hands.check_claim("No problem, the timer has two hours left."), None)
    check("'cancelled' with no cancel_timer, one timer: made true",
          bedroom_hands.check_claim("You're right, sorry. I've cancelled the \"timer\" now."), None)
    check("so it is gone", bedroom_hands._timers, {})
    await bedroom_hands.set_timer(5, "pasta", heard="pasta five minutes")
    await bedroom_hands.set_timer(9, "oven", heard="oven nine minutes")
    bedroom_hands._timer_tool_at = bedroom_hands._corrected_at = float("-inf")
    claims("with two running she is told to pick one",
           bedroom_hands.check_claim("Ho annullato il timer."), "Call cancel_timer now")
    check("and neither is cancelled for her", sorted(bedroom_hands._timers), ["oven", "pasta"])
    await bedroom_hands.cancel_timer("pasta")
    check("after a real cancel_timer, saying so is fine",
          bedroom_hands.check_claim("Il timer della pasta è annullato."), None)
    await bedroom_hands.cancel_timer("oven")
    bedroom_hands._timer_tool_at = bedroom_hands._corrected_at = float("-inf")
    claims("'Sveglia impostata!' with nothing set: told to say it is not",
           bedroom_hands.check_claim("Sveglia impostata! A che ora ti serve domani mattina?"), "set_timer was never called")
    bedroom_hands._corrected_at = float("-inf")
    claims("nor 'te la metto subito' a sentence later",
           bedroom_hands.check_claim("Perfetto, sveglia alle 8! Te la metto subito."), "nothing was")
    bedroom_hands._corrected_at = float("-inf")
    check("saying there is no alarm clock is not a claim",
          bedroom_hands.check_claim("Non posso mettere una sveglia, non ce l'ho."), None)
    check("nor 'no alarm set'", bedroom_hands.check_claim("There's no alarm set."), None)
    check("nor asking", bedroom_hands.check_claim("Vuoi che imposti un timer?"), None)
    await bedroom_hands.set_timer(5, "pasta", heard="cinque minuti per la pasta")
    check("just after set_timer, 'timer set' is true", bedroom_hands.check_claim("Timer set for the pasta."), None)
    bedroom_hands._timer_tool_at = float("-inf")
    check("and with one running, still true later", bedroom_hands.check_claim("Il timer è impostato."), None)
    claims("but an alarm is not a timer",
           bedroom_hands.check_claim("Sveglia impostata per domani."), "nothing was")
    await bedroom_hands.cancel_timer("pasta")
    bedroom_hands._corrected_at = float("-inf")

    import display
    dump = (
        "- STREAM_VOICE_CALL:\n   Muted: false\n   Current: 2 (speaker): 3\n"
        "- STREAM_MUSIC:\n   Muted: false\n   Min: 0\n   Max: 15\n   streamVolume:0\n"
        "   Current: 2 (speaker): 0, 4000000 (usb_headset): 4, 40000000 (default): 5\n"
        "   Devices: speaker\n- STREAM_ALARM:\n   Muted: false\n   Current: 2 (speaker): 6\n"
    )
    check("the speaker's media volume is read from dumpsys", display.speaker_volume(dump), 0)
    check("not another stream's", display.speaker_volume(dump.replace("(speaker): 0", "(speaker): 8")), 8)
    check("muted counts as 0",
          display.speaker_volume(dump.replace("(speaker): 0", "(speaker): 8").replace(
              "STREAM_MUSIC:\n   Muted: false", "STREAM_MUSIC:\n   Muted: true")), 0)
    check("nothing to read, no answer", display.speaker_volume("garbage"), None)
    calls = []
    volume = {"now": 0}

    async def fake_run(*args, timeout=15):
        calls.append(args)
        if args[0] == "connect":
            return 0, "already connected"
        if "--set" in args:
            volume["now"] = int(args[-1])
            return 0, ""
        return 0, dump.replace("(speaker): 0", f"(speaker): {volume['now']}")

    real_run, display._run = display._run, fake_run
    real_adb, display.ADB = display.ADB, Path(__file__)
    try:
        kitchen_station = stations.KITCHEN
        done = await display.keep_audible(kitchen_station)
        claims("at 0 the kitchen speaker is put back", done, "put it back to 8 of 15")
        check("over media_session, stream 3", any("media_session" in a and "3" in a for a in calls), True)
        check("already audible, nothing done", await display.keep_audible(kitchen_station), None)
        import dataclasses
        volume["now"] = 0
        check("a station without restore_volume is left alone",
              await display.keep_audible(dataclasses.replace(kitchen_station, restore_volume=0)), None)
    finally:
        display._run, display.ADB = real_run, real_adb

    import cues
    check("Italian is told from its small words", cues.language_of("Come è stato Nonno questa settimana?"), "it")
    check("and English", cues.language_of("How has Dad been this week?"), "en")
    check("nothing to go by: the station's language", cues.language_of("", "en"), "en")
    real_dir, cues.DIR = cues.DIR, box / "cues"
    try:
        check("a voice with no lines recorded says nothing", cues.pick("Umbriel", "it"), None)
        for i in range(3):
            path = cues.DIR / "Umbriel" / f"it_{i}.pcm"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bytes([i]) * 4)
        picked = [cues.pick("Umbriel", "it")[0] for _ in range(30)]
        check("never the same line twice running", any(a == b for a, b in zip(picked, picked[1:])), False)
        check("and every line gets used", sorted(set(picked)), [0, 1, 2])
        check("no English recorded, no English line", cues.pick("Umbriel", "en"), None)
    finally:
        cues.DIR = real_dir

    import bot as bot_module
    from pipecat.frames.frames import BotStartedSpeakingFrame, OutputAudioRawFrame
    from pipecat.processors.frame_processor import FrameDirection

    class Turn:
        awake = True
        turn_ended_at = 0.0

    echo, turn = bot_module.EchoGate(), Turn()
    echo.push_frame = lambda *_a, **_k: asyncio.sleep(0)
    turn.turn_ended_at = time.monotonic()
    check("no tool running, no word", bot_module.hold_on_due(echo, turn), False)
    echo.hold(30)
    check("a tool still running after the question: a word", bot_module.hold_on_due(echo, turn), True)
    await echo.process_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
    check("not while she is talking", bot_module.hold_on_due(echo, turn), False)
    echo._speaking = False
    check("nor once she has said her own 'fammi controllare'", bot_module.hold_on_due(echo, turn), False)
    turn.turn_ended_at = time.monotonic() + 1
    turn.awake = False
    check("nor after the conversation is over", bot_module.hold_on_due(echo, turn), False)
    echo.release()

    pushed = []
    cue = bot_module.Cue()

    async def keep(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    cue.push_frame = keep
    await cue.play(b"\1\0" * 24000)
    check("a second of line goes out as 40 ms frames", len(pushed), 25)
    check("at 24 kHz mono, as recorded",
          {(f.sample_rate, f.num_channels, type(f)) for f in pushed}, {(24000, 1, OutputAudioRawFrame)})

    check("set_timer asks for what was heard", "heard" in next(
        s for s in bedroom_hands.schemas() if s.name == "set_timer").required, True)
    tools._hands.clear()

    import bot
    import display

    upstairs = bot.system_prompt(station=bedroom)
    kitchen = bot.system_prompt()
    claims("the bedroom prompt says where it is", upstairs, "Galaxy S9 edge phone, in Alex's bedroom")
    claims("that the camera cannot see the speaker there", upstairs, "There is no camera in Alex's bedroom")
    claims("and what 'here' means", upstairs, "'here' means the one in Alex's bedroom")
    claims("the kitchen's knows about the bedroom device", kitchen, "Galaxy S9 edge phone in Alex's bedroom")
    check("and has no 'no camera' line", "There is no camera" in kitchen, False)
    check("each station gets its own display watch",
          display.display_watch(bedroom) is display.display_watch(stations.station(None)), False)
    check("on its own DevTools port",
          display.display_watch(bedroom)._port != display.display_watch(stations.station(None))._port, True)

    from fastapi.testclient import TestClient

    import server

    started: list = []
    server.bot.bot = lambda *a, **k: started.append(a)
    with TestClient(server.app) as client:
        response = client.post(
            "/api/offer", json={"sdp": "v=0", "type": "offer", "request_data": {"station": "garage"}}
        )
    check("the server refuses an offer for an unknown station", response.status_code, 404)
    check("and starts nothing", started, [])


async def wake_arbitration() -> None:
    print("\nwake arbitration: one 'alexa', one answer")
    from collections import deque

    import bot

    def heard(gate, room: float, word: float) -> None:
        """Four seconds of the room at one level, then a second of the word."""
        gate._frame_seconds = 0.02
        gate._levels = deque([room] * 200 + [word] * 50, maxlen=250)

    near, far = bot.WakeGate(station="kitchen"), bot.WakeGate(station="bedroom")
    heard(near, 100, 3200)
    heard(far, 300, 900)
    check("the word stands well above the kitchen's quiet", round(near.clarity()), 30)
    check("and barely above the bedroom's, though its gain is higher", round(far.clarity()), 10)
    check("no history, no score", bot.WakeGate().clarity(), 0.0)

    arbiter = bot.WakeArbiter(window=1.5)
    check("the first to hear it wakes", arbiter.claim(near, near.clarity()), True)
    near._wake()
    check("a fainter hearing elsewhere does not", arbiter.claim(far, far.clarity()), False)
    check("and the kitchen stays awake", near.awake, True)
    await near.sleep_now("test")

    arbiter = bot.WakeArbiter(window=1.5)
    arbiter.claim(far, far.clarity())
    far._wake()
    check("a clearer hearing just after still wins", arbiter.claim(near, near.clarity()), True)
    await asyncio.sleep(0.01)
    check("and the bedroom goes back to sleep", far.awake, False)

    arbiter = bot.WakeArbiter(window=1.5)
    far._wake()
    far._woke_at -= 60
    arbiter.claim(far, far.clarity())
    arbiter.claim(near, near.clarity())
    await asyncio.sleep(0.01)
    check("a conversation already going is not cut off", far.awake, True)
    await far.sleep_now("test")

    arbiter = bot.WakeArbiter(window=1.5)
    arbiter.claim(far, far.clarity())
    when, clarity, voice, gate = arbiter._claims["bedroom"]
    arbiter._claims["bedroom"] = (when - 5, clarity, voice, gate)
    check("two wake words seconds apart are two wake words", arbiter.claim(near, 1.0), True)
    check("a station is never its own rival", arbiter.claim(near, 0.0), True)

    # 2026-11-22 18:24: called from the kitchen, taken by the S9 in the quieter bedroom.
    arbiter = bot.WakeArbiter(window=1.5)
    kitchen, bedroom = bot.WakeGate(station="kitchen"), bot.WakeGate(station="bedroom")
    check("the kitchen hears it first", arbiter.claim(kitchen, 47.0, -34.0), True)
    kitchen._wake()
    check("the bedroom, clearer over its quiet room but fainter, does not take it",
          arbiter.claim(bedroom, 49.0, -41.0), False)
    await asyncio.sleep(0.01)
    check("and the kitchen stays awake", kitchen.awake, True)
    await kitchen.sleep_now("test")
    arbiter = bot.WakeArbiter(window=1.5)
    arbiter.claim(kitchen, 30.0, -45.0)
    kitchen._wake()
    check("called at the S9 itself, the bedroom still takes it", arbiter.claim(bedroom, 60.0, -27.0), True)
    await asyncio.sleep(0.01)
    check("and the kitchen goes back to sleep", kitchen.awake, False)
    check("the word's level is measured", round(near.voice_db() or 0), -20)

    # 10-31 10:22: the kitchen woke at 15 dB during a bedroom conversation.
    arbiter = bot.WakeArbiter(window=1.5)
    bedroom, kitchen = bot.WakeGate(station="bedroom", arbiter=arbiter), bot.WakeGate(station="kitchen", arbiter=arbiter)
    bedroom.words = kitchen.words = ("iris",)
    bedroom._wake()
    bedroom._woke_at -= 60
    check("while another room talks, a faint wake is that room carrying", arbiter.claim(kitchen, 15.0), False)
    check("a clear one still wakes", arbiter.claim(kitchen, 40.0), True)
    await bedroom.sleep_now("test")
    check("and once it is over, faint wakes count again", arbiter.claim(kitchen, 15.0), True)
    bedroom.words = ()
    bedroom._wake()
    bedroom._awake_until = float("inf")
    check("a station awake for good, its wake word down, is not a conversation", arbiter.claim(kitchen, 15.0), True)
    await bedroom.cleanup()
    check("a closed station leaves the arbiter", bedroom in arbiter._gates, False)

    # 2026-10-31: 82 kitchen wakes, the faint ones all set off by the room.
    from wyoming.wake import Detection

    class Service:
        def __init__(self, n: int) -> None:
            self.events = [Detection(name="iris").event() for _ in range(n)]

        async def read_event(self):
            return self.events.pop(0) if self.events else None

    gate = bot.WakeGate(station="kitchen")
    gate._client = Service(1)
    heard(gate, 300, 900)
    await gate._read_loop()
    check("a wake word under the floor wakes nobody", gate.awake, False)
    gate._client = Service(1)
    heard(gate, 100, 3200)
    await gate._read_loop()
    check("one standing clear of the room does", gate.awake, True)
    gate._client = Service(1)
    gate._awake_until = 0.0
    heard(gate, 300, 900)
    await gate._read_loop()
    check("and once awake, a faint one still keeps her listening", gate._awake_until > 0, True)
    await gate.sleep_now("test")

    from speaker import Speaker, at_station
    nearer_grandpa = Speaker("Grandpa", "voice", "test", {"Alex": 0.70, "Grandpa": 0.85})
    check("in his room, still passing for Alex keeps it his",
          at_station(nearer_grandpa, "Alex", "the bedroom").label, "Alex")
    not_him = Speaker("Grandpa", "voice", "test", {"Alex": 0.45, "Grandpa": 0.85})
    check("a voice that is not his is somebody else", at_station(not_him, "Alex", "the bedroom").label, "Grandpa")
    short_turn = Speaker("Grandpa", "voice", "test", {"Alex": 0.598, "Grandpa": 0.68})
    check("a short turn of his, nearer nobody for sure, stays his (11-08)",
          at_station(short_turn, "Alex", "the bedroom").label, "Alex")
    check("and so does the next one at 0.75",
          at_station(Speaker("Grandpa", "voice", "test", {"Alex": 0.67, "Grandpa": 0.75}),
                     "Alex", "the bedroom").label, "Alex")
    check("a voice with no scores is taken at its word",
          at_station(Speaker("Grandpa", "voice", "test"), "Alex", "the bedroom").label, "Grandpa")


async def devices_only_when_asked() -> None:
    print("\na device is only switched when somebody asked for one")
    kitchen = tools.KitchenTools(notify=lambda **_: None, speak=lambda *_a: asyncio.sleep(0), working=lambda _b: None)
    switched = []

    async def control(_registry, device, action, *_rest):
        switched.append((device, action))
        return {"ok": True}

    saved, saved_wait = tools.devices.control, tools.ASKED_WAIT
    tools.devices.control, tools.ASKED_WAIT = control, 0.3
    try:
        kitchen.asked = lambda: "Vuoi dire a nonno di finire sto puzzle? Ma seriamente, eh?"
        result = await kitchen.control_device("tv", "turn_off", room="upstairs")
        check("the puzzle: refused", (result.get("refused"), switched), (True, []))
        kitchen.asked = lambda: "Non lo so. No, non lo so."
        result = await kitchen.control_device("tv", "volume_up", room="upstairs")
        check("'non lo so': refused", (result.get("refused"), switched), (True, []))
        kitchen.asked = lambda: "Spegni la tele di sopra."
        await kitchen.control_device("tv", "turn_off", room="upstairs")
        check("'spegni la tele': done", switched, [("tv", "turn_off")])
        kitchen.asked = lambda: "Sì. Vuoi che spenga la TV di sopra?"
        await kitchen.control_device("tv", "turn_off", room="upstairs")
        check("yes to her question: done", len(switched), 2)
        words = ["Grazie"]
        kitchen.asked = lambda: " ".join(words)
        task = asyncio.create_task(kitchen.control_device("light", "turn_on"))
        await asyncio.sleep(0.1)
        words.append("accendi la luce")
        await task
        check("words landing just after the call still count", len(switched), 3)
        kitchen.asked = None
        await kitchen.control_device("light", "turn_off")
        check("with nothing to go by, it goes through", len(switched), 4)
    finally:
        tools.devices.control, tools.ASKED_WAIT = saved, saved_wait


async def voices_and_hermes() -> None:
    print("\nvoice tools only where voices are told apart; Hermes told the date")
    import json

    import bot
    from stations import KITCHEN

    kitchen = tools.KitchenTools(notify=lambda **_: None, speak=lambda *_a: asyncio.sleep(0), working=lambda _b: None)
    saved = os.environ.get("KITCHEN_VOICE_MODEL")
    try:
        os.environ["KITCHEN_VOICE_MODEL"] = "gemini"
        names = {s.name for s in kitchen.schemas()}
        check("on Gemini, with the house's own turns, voices are taught", tools.VOICE_TEACHING <= names, True)
        check("with the voice part of the prompt", "use learn_voice" in bot.system_prompt(station=KITCHEN), True)
        os.environ["KITCHEN_VOICE_LOCAL_TURNS"] = "0"
        names = {s.name for s in kitchen.schemas()}
        check("without them there is no learn_voice", names & tools.VOICE_TEACHING, set())
        check("but who_is_speaking stays", "who_is_speaking" in names, True)
        prompt = bot.system_prompt(station=KITCHEN)
        check("and the prompt says faces only", ("go by faces for now" in prompt, "learn_voice" in prompt), (True, False))
        check("the template leaves no placeholder", "{voices}" in prompt, False)
        del os.environ["KITCHEN_VOICE_LOCAL_TURNS"]
        os.environ["KITCHEN_VOICE_MODEL"] = "openai"
        check("on OpenAI they are back", tools.VOICE_TEACHING <= {s.name for s in kitchen.schemas()}, True)
        check("with the voice part of the prompt", "use learn_voice" in bot.system_prompt(station=KITCHEN), True)
    finally:
        if saved is None:
            os.environ.pop("KITCHEN_VOICE_MODEL", None)
        else:
            os.environ["KITCHEN_VOICE_MODEL"] = saved

    asked = []

    class Reply:
        def read(self):
            return b'{"choices": [{"message": {"content": "ok"}}]}'

    def urlopen(request, timeout):
        asked.append(json.loads(request.data)["messages"][0]["content"])
        return Reply()

    with patch("urllib.request.urlopen", urlopen), patch.object(tools, "secret", lambda _k: "x"), \
            patch.object(memory, "lately", lambda present=(): ["Alex: is in Ferrara (told 25 Oct)"]):
        await kitchen.ask_hermes("Dov'è Alex?")
        nonno = tools.KitchenTools(
            notify=lambda **_: None, speak=lambda *_a: asyncio.sleep(0), working=lambda _b: None,
            in_kitchen=lambda: ("Grandpa",),
        )
        await nonno.ask_hermes("Dov'è Alex?")
    claims("Hermes is told today's date", asked[0], f"{datetime.now():%A} {datetime.now().day} {datetime.now():%B}")
    claims("and to answer with what is true today", asked[0], "true today")
    check("the question is still there", asked[0].endswith("Dov'è Alex?"), True)
    check("nobody recognised: Hermes is not handed the family's news", "Ferrara" in asked[0], False)
    claims("Nonno in the room: it is, so Hermes cannot answer from last week", asked[1], "Ferrara")


def web_search() -> None:
    print("\nweb search: the internet without Hermes, on Gemini only")
    import os

    import bot
    import house
    from stations import KITCHEN

    kitchen = tools.KitchenTools(notify=lambda **_: None, speak=lambda *_a: asyncio.sleep(0), working=lambda _b: None)

    def hermes() -> str:
        return next(s.description for s in kitchen.schemas() if s.name == "ask_hermes")

    saved = {k: os.environ.get(k) for k in ("KITCHEN_VOICE_MODEL", "KITCHEN_WEB_SEARCH")}
    try:
        os.environ["KITCHEN_VOICE_MODEL"] = "gemini"
        os.environ.pop("KITCHEN_WEB_SEARCH", None)
        check("Gemini searches by default", house.web_search(), True)
        prompt = bot.system_prompt(station=KITCHEN)
        check("she is told to search the internet herself", "look it up with Google Search yourself" in prompt, True)
        check("and where home is", bot.HOME_PLACE in prompt, True)
        check("the template leaves no placeholder", "{current_facts}" in prompt, False)
        check("Hermes is told off the internet", "Never for anything on the internet" in hermes(), True)
        check("nor the calendar, which it does not have", "Never for the calendar" in hermes(), True)
        check("which is hers instead", "The calendar is yours" in prompt, True)

        os.environ["KITCHEN_WEB_SEARCH"] = "0"
        check("the switch turns it off", house.web_search(), False)
        check("and the internet goes back to Hermes", "ask the household agent, and never answer it from memory" in bot.system_prompt(station=KITCHEN), True)
        check("Hermes offers web access again", "web access" in hermes(), True)

        os.environ.pop("KITCHEN_WEB_SEARCH")
        os.environ["KITCHEN_VOICE_MODEL"] = "openai"
        check("OpenAI has no search to use", house.web_search(), False)
        check("so it never hears of Google Search", "Google Search" in bot.system_prompt(station=KITCHEN), False)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


async def calendar(registry) -> None:
    print("\ncalendar: Alex's, read and added to by voice")
    from datetime import date, time

    import calendars

    sunday = date(2026, 10, 18)
    day = lambda text: calendars.day_from(text, today=sunday)  # noqa: E731
    check("tomorrow", day("tomorrow"), date(2026, 10, 19))
    check("domani", day("domani"), date(2026, 10, 19))
    check("dopodomani", day("dopodomani"), date(2026, 10, 20))
    check("Friday is this week's", day("Friday"), date(2026, 10, 23))
    check("venerdì too", day("venerdì"), date(2026, 10, 23))
    check("'on Friday'", day("on Friday"), date(2026, 10, 23))
    check("Sunday said on a Sunday is next week's", day("Sunday"), date(2026, 10, 25))
    check("23 October", day("23 October"), date(2026, 10, 23))
    check("October 23rd", day("October 23rd"), date(2026, 10, 23))
    check("venerdì 23 ottobre", day("venerdì 23 ottobre"), date(2026, 10, 23))
    check("a month gone by is next year's", day("3 January"), date(2027, 1, 3))
    check("an ISO date", day("2026-11-02"), date(2026, 11, 2))
    try:
        day("whenever")
        check("nonsense is refused", "accepted", "refused")
    except ValueError:
        check("nonsense is refused", "refused", "refused")
    check("20:00", calendars.time_from("20:00"), time(20, 0))
    check("8pm", calendars.time_from("8pm"), time(20, 0))
    check("8:30 pm", calendars.time_from("8:30 pm"), time(20, 30))
    check("alle 9", calendars.time_from("alle 9"), time(9, 0))
    check("20.30", calendars.time_from("20.30"), time(20, 30))
    check("blank is all day", calendars.time_from(""), None)
    check("read back as a date", calendars.spoken(date(2026, 10, 23), time(20, 0)), "Friday 23 October at 20:00")

    entities = [
        {"entity_id": "calendar.alex", "attributes": {"friendly_name": "Alex"}},
        {"entity_id": "calendar.holidays_in_italy", "attributes": {"friendly_name": "Festività in Italia"}},
        {"entity_id": "light.kitchen", "attributes": {}},
    ]
    calls = []

    async def states():
        return entities

    async def call(domain, service, data=None, *, response=False, timeout=15):
        calls.append((domain, service, data))
        if service == "get_events":
            return {"service_response": {
                "calendar.alex": {"events": [
                    {"start": "2026-10-19T20:00:00+02:00", "end": "2026-10-19T22:00:00+02:00", "summary": "Dinner with Marco", "location": "Da Giacomo"},
                    {"start": "2026-10-19T09:00:00+02:00", "end": "2026-10-19T09:30:00+02:00", "summary": "Dentist"},
                ]},
                "calendar.holidays_in_italy": {"events": []},
            }}
        return []

    saved = calendars.ha_states, calendars.ha_call
    calendars.ha_states, calendars.ha_call = states, call
    try:
        check("the holidays calendar is not the one added to", calendars.writable(await calendars.calendars()), "calendar.alex")

        stranger = hands(registry, label=None)
        refused = await stranger.read_calendar("tomorrow")
        check("someone unrecognised cannot hear it", refused.get("refused"), True)
        nonno = hands(registry, label="Nonno", source="face")
        check("nor can Nonno add to it", (await nonno.add_to_calendar("Golf", "Friday")).get("refused"), True)
        check("and nothing reached Home Assistant", calls, [])

        alex = hands(registry, label="Alex")
        heard = await alex.read_calendar("tomorrow")
        check("every calendar is read", calls[-1][2]["entity_id"], ["calendar.alex", "calendar.holidays_in_italy"])
        check("in order of the day", [e["what"] for e in heard["events"]], ["Dentist", "Dinner with Marco"])
        check("with the time span", heard["events"][1]["when"], "Mon 19 Oct 20:00–22:00")
        check("and where", heard["events"][1]["where"], "Da Giacomo")

        calls.clear()
        added = await alex.add_to_calendar("Dinner with Marco", "venerdì", "8pm", where="Da Giacomo")
        domain, service, data = calls[0]
        check("it is created in Google, through HA", (domain, service, data["entity_id"]), ("calendar", "create_event", "calendar.alex"))
        friday = calendars.day_from("venerdì")
        check("at the day and time said", data["start_date_time"], f"{friday.isoformat()} 20:00:00")
        check("lasting an hour by default", data["end_date_time"], f"{friday.isoformat()} 21:00:00")
        check("with where", data["location"], "Da Giacomo")
        check("and is read back", added["on"], calendars.spoken(friday, time(20, 0)))

        calls.clear()
        await alex.add_to_calendar("Mamma's birthday", "3 January")
        data = calls[0][2]
        check("no time is all day", ("start_date" in data, "start_date_time" in data), (True, False))
        check("ending the next day, as Google wants", data["end_date"] > data["start_date"], True)

        calls.clear()
        check("a day it cannot read is asked about", "ask which day" in (await alex.add_to_calendar("Gym", "someday"))["error"], True)
        check("and nothing is created", calls, [])

        entities[:] = [e for e in entities if not e["entity_id"].startswith("calendar.")]
        check("no calendar connected says so", "No calendar is connected" in (await alex.read_calendar())["error"], True)
    finally:
        calendars.ha_states, calendars.ha_call = saved


def character(box: Path) -> None:
    print("\ncharacter: how formal she is, person by person")
    saved = people.PROFILES
    path = box / "character.yaml"
    try:
        people.PROFILES = path

        def note(level: str) -> str:
            path.write_text(
                f'"Grandpa":\n  call_them: Bruno\n  address_as: Signor Bruno\n'
                + (f"  character: {level}\n" if level else "")
            )
            return people.briefing(("Grandpa",)) or ""

        plain = note("")
        check("no level: the title stands", 'Address Bruno as "Signor Bruno"' in plain, True)
        check("and no character text", "set aside the housekeeper" in plain, False)
        check("composed is the same as none", note("composed"), plain)
        warm = note("warm")
        check("warm drops the title", "Signor Bruno" in warm, False)
        check("and uses 'tu'", "'tu'" in warm, True)
        check("but does not tease", "cheeky" in warm, False)
        cheeky = note("cheeky")
        check("cheeky teases", "cheeky and opinionated" in cheeky, True)
        check("with mild exclamations only", ("porca miseria" in cheeky, "cazzo" in cheeky), (True, False))
        check("and is dropped when he is hurt", "drop all of it at once" in cheeky, True)
        salty = note("salty")
        check("salty swears", "cazzo" in salty, True)
        check("never blasphemy", "Never blasphemy" in salty, True)
        check("and is dropped when he is hurt too", "drop all of it at once" in salty, True)
        check("an unknown level is ignored, not guessed", "set aside the housekeeper" in note("rude"), False)
    finally:
        people.PROFILES = saved


async def distress_net() -> None:
    print("\ndistress: hurt or fallen means an alert, whatever the model does")
    import distress

    for said in (
        "mi sono girato male e adesso mi fa male la schiena", "Sono caduto in bagno", "aiuto!",
        "non mi sento bene", "mi gira la testa", "non riesco ad alzarmi", "chiama un'ambulanza",
        "I fell in the kitchen", "it hurts", "help me", "I feel dizzy", "I can't get up",
    ):
        check(f"alerts on {said!r}", distress.distressed(said), True)
    for said in (
        "mi dai un aiuto con la ricetta?", "che male c'è a mangiare un dolce?", "the Inter match was painful to watch",
        "il mal di testa di ieri è passato",
    ):
        check(f"not on {said!r}", distress.distressed(said), False)

    alerted = [float("-inf")]
    sent, told = [], []

    async def alert(text):
        alerted[0] = time.monotonic()
        sent.append(text)
        return {"ok": True}

    async def tell(text):
        told.append(text)

    net = distress.DistressNet(lambda: alerted[0], alert, tell, grace=0.05, quiet=60)
    net.heard("mi fa male la schiena")
    alerted[0] = time.monotonic()
    await asyncio.sleep(0.1)
    check("the model alerting first means no second alert", sent, [])

    alerted[0] = float("-inf")
    net.heard("sono caduto")
    net.heard("sono caduto, non riesco ad alzarmi")
    await asyncio.sleep(0.1)
    check("the model not alerting means the net does, once", sent, ["sono caduto"])
    check("and she is told to say so", len(told), 1)
    net.heard("mi fa ancora male")
    await asyncio.sleep(0.1)
    check("one alert per incident", len(sent), 1)
    net.heard("buongiorno")
    check("ordinary talk costs nothing", net._pending, None)


async def main() -> int:
    with tempfile.TemporaryDirectory() as box:
        root = Path(box)
        habits.DB = root / "habits.db"
        await rooms_and_access(root)
        await identification(root)
        await remembering(root)
        await messages(root)
        await errand_kinds(root)
        await errands_by_voice(root)
        await routines_by_voice(root)
        await morning(root)
        await coming_events(root)
        await house_rules(root)
        await blank_recording(root)
        await house_note(root)
        await stations_and_rooms(root)
        await wake_arbitration()
        web_search()
        await calendar(fresh_house(root)[1])
        character(root)
        await distress_net()
        await devices_only_when_asked()
        await voices_and_hermes()
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
