#!/usr/bin/env python3
"""Introducing somebody new to Iris, and filing their face in Frigate.

    ./.venv/bin/python test_faces.py

Frigate, the vision model and WhatsApp are all stand-ins: nothing is filed in
the real face library and nobody is messaged.
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import json
import tempfile
import urllib.error
from pathlib import Path

import cv2
import numpy as np

import faces
import outbox
import test_household as house
import tools
from stations import station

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
    check(what, want.lower() in str(got).lower(), True)


PICTURE = cv2.imencode(".webp", np.full((60, 60, 3), 128, np.uint8))[1].tobytes()


def crop(event: str, guess: str = "unknown", score: float = 0.1, at: float = 1000.5) -> str:
    return f"{event}-{at}-{guess}-{score}.webp"


class Frigate:
    def __init__(self) -> None:
        self.library: dict[str, list[str]] = {
            "Alex": ["c1.webp", "c2.webp", "c3.webp"], "Rosa": ["g1.webp", "g2.webp"], "train": [],
        }
        self.events: list[dict] = []
        self.posted: list[tuple[str, dict]] = []
        self.fetched: list[str] = []
        self.recognised = {"success": True, "face_name": "unknown", "score": 0.2}
        self.eye: dict = {"match": None, "sure": False}
        self.looks = {"1": "red jumper, short dark hair", "2": "glasses and a grey beard"}
        self.asked: list[str] = []
        self.down = False
        self.recognise_in_turn: list = []
        self.eye_in_turn: list[dict] = []

    def person(self, event: str, name: str | None = None, crops: tuple[str, ...] = ()) -> None:
        self.events.append({"id": event, "sub_label": name, "end_time": None})
        self.library["train"].extend(crops)

    def install(self) -> None:
        def get_json(path, timeout=10):
            if self.down:
                raise urllib.error.URLError("connection refused")
            return json.loads(json.dumps(self.library if path == "/api/faces" else self.events))

        def get_bytes(path, timeout=10):
            self.fetched.append(path)
            return PICTURE

        def post_json(path, body=None, timeout=15):
            self.posted.append((path, body or {}))
            return {"success": True}

        faces._get_json, faces._get_bytes, faces._post_json = get_json, get_bytes, post_json
        def recognize(image, timeout=15):
            if self.recognise_in_turn:
                said = self.recognise_in_turn.pop(0)
                if said == "fail":
                    raise urllib.error.HTTPError("/api/faces/recognize", 500, "no face", {}, None)
                return said
            return dict(self.recognised)

        def ask_eye(image, question, as_json=False, timeout=30, detail="low"):
            self.asked.append(question)
            if "point them out" in question:
                return json.dumps(self.looks)
            return json.dumps(self.eye_in_turn.pop(0) if self.eye_in_turn else self.eye)

        faces._recognize = recognize
        faces.situation.ask_eye = ask_eye


async def main() -> int:
    box = Path(tempfile.mkdtemp(prefix="faces_"))
    house.fresh_people(box)
    _, registry = house.fresh_house(box)
    told: list[str] = []

    async def fake_tell(text, media=None):
        told.append(text)
        return {"ok": True}

    outbox.tell_owner = fake_tell
    faces.NEVER = box / "never_remember.txt"
    faces.NEVER.write_text("# test list\nZed\n")

    print("names and files")
    check("a crop's file name gives its event, guess and score",
          faces._parse("1796391544.13917-2bokem-1796391544.633086-unknown-0.03.webp"),
          ("1796391544.13917-2bokem", "unknown", 0.03))
    check("so does one guessed as somebody with an apostrophe", faces._parse("1.2-ab-3.4-Grandpa-0.81.webp")[1:], ("Grandpa", 0.81))
    check("a name is tidied for filing", faces.clean("  marco de luca!! "), "Marco De Luca")
    check("the never list matches however it is said", (faces.never("zed"), faces.never("Zèd Rossi"), faces.never("Marco")), (True, True, False))

    print("\none newcomer, introduced by Alex")
    f = Frigate(); f.install()
    f.person("1.1-alex", "Alex")
    f.person("1.2-marco", None, (crop("1.2-marco", at=1000.1), crop("1.2-marco", at=1000.9)))
    kitchen = house.hands(registry, "Alex", in_kitchen=("Alex",))
    out = await kitchen.introduce_person("marco")
    check("he is remembered under the name given", out.get("remembered"), "Marco")
    check("a new name is created, then his crops filed under it, newest first", f.posted, [
        ("/api/faces/Marco/create", {}),
        ("/api/faces/train/Marco/classify", {"training_file": crop("1.2-marco", at=1000.9)}),
        ("/api/faces/train/Marco/classify", {"training_file": crop("1.2-marco", at=1000.1)}),
    ])
    claims("she introduces herself, with humour", out.get("tell_them"), "introduce yourself")
    claims("and says she will know him", out.get("tell_them"), "recognise marco from now on")
    await asyncio.sleep(0)
    check("Alex is told who introduced whom", told, ["🙂 Kitchen — Alex introduced Marco; Iris will recognise them from now on (2 face pictures in Frigate)."])
    check("the vision check was not shown Alex, whom the camera had already named",
          any("/Alex/" in p for p in f.fetched), False)

    print("\nsomebody known that Frigate missed")
    for what, setup in (
        ("its own guess when it saved the crop", lambda f: f.person("2.1-x", None, (crop("2.1-x", "Rosa", 0.72),))),
        ("recognising the crop again", lambda f: (f.person("2.1-x", None, (crop("2.1-x"),)),
                                                   f.recognised.update(face_name="Rosa", score=0.83))),
        ("a second crop recognised", lambda f: (f.person("2.1-x", None, (crop("2.1-x", at=1.1), crop("2.1-x", at=1.2))),
                                               setattr(f, "recognise_in_turn", ["fail", {"success": True, "face_name": "Rosa", "score": 0.7}]))),
    ):
        f = Frigate(); f.install(); setup(f)
        out = await house.hands(registry, "Alex").introduce_person("Anna")
        check(f"is not a stranger, by {what}", (out.get("nobody_new"), f.posted), (True, []))
    f = Frigate(); f.install()
    f.person("2.1-x", None, (crop("2.1-x"),))
    f.eye.update(match=1, sure=True)
    out = await house.hands(registry, "Alex").introduce_person("Anna")
    check("a vision model that takes them for somebody known only makes her ask",
          (out.get("who_is_who"), f.posted), ([{"which": 1, "looks": "red jumper, short dark hair", "might_be": "Alex"}], []))
    claims("to confirm", out.get("tell_them"), "ask them to confirm")
    f = Frigate(); f.install()
    f.person("2.1-x", None, (crop("2.1-x", at=1.1), crop("2.1-x", at=1.2)))
    f.eye_in_turn = [{"match": 1, "sure": True}, {"match": 3, "sure": True}]
    out = await house.hands(registry, "Alex").introduce_person("Anna")
    check("two crops it cannot agree on do not count", out.get("remembered"), "Anna")
    f = Frigate(); f.install()
    f.person("2.1-x", None, (crop("2.1-x"),))
    f.eye.update(match=1, sure=False)
    out = await house.hands(registry, "Alex").introduce_person("Anna")
    check("nor one it is not sure of", out.get("remembered"), "Anna")
    f = Frigate(); f.install()
    f.person("2.2-a", None, (crop("2.2-a"),))
    f.person("2.3-b", None)
    out = await house.hands(registry, "Alex").introduce_person("Anna")
    check("a face beside somebody whose face is unseen is not filed: she asks",
          (len(out.get("who_is_who") or []), f.posted), (2, []))

    print("\nseveral newcomers")
    f = Frigate(); f.install()
    f.person("3.1-nonno", "Grandpa")
    f.person("3.2-a", None, (crop("3.2-a"),))
    f.person("3.3-b", None, (crop("3.3-b"),))
    kitchen = house.hands(registry, "Grandpa", in_kitchen=("Grandpa",))
    out = await kitchen.introduce_person("Luca")
    check("she is given each by how they look", out.get("who_is_who"),
          [{"which": 1, "looks": "red jumper, short dark hair"}, {"which": 2, "looks": "glasses and a grey beard"}])
    claims("and asks which is which", out.get("tell_them"), "ask which of them is luca")
    check("nothing is filed yet", f.posted, [])
    out = await kitchen.introduce_person("Luca", which=2)
    check("the one pointed out is filed", (out.get("remembered"), f.posted[-1][1]), ("Luca", {"training_file": crop("3.3-b")}))
    check("without introducing herself twice", "introduce yourself" in out.get("tell_them", "").lower(), False)
    f.library["train"].remove(crop("3.3-b"))
    f.library["Luca"] = [crop("3.3-b")]
    f.events = [e for e in f.events if e["id"] != "3.3-b"] + [{"id": "3.3-b", "sub_label": "Luca", "end_time": None}]
    out = await kitchen.introduce_person("Sara", which=1)
    check("and the other by the next name", (out.get("remembered"), f.posted[-1][1]), ("Sara", {"training_file": crop("3.2-a")}))
    out = await kitchen.introduce_person("Sara", which=2)
    claims("the numbers do not shift once one is filed", out.get("error"), "already remembered as luca")
    out = await kitchen.introduce_person("Sara", which=5)
    claims("a number out of range is an error", out.get("error"), "which is 1 to")
    f = Frigate(); f.install()
    f.person("3.4-a", None, (crop("3.4-a"),))
    f.person("3.5-b", None)
    kitchen = house.hands(registry, "Alex")
    await kitchen.introduce_person("Bea")
    out = await kitchen.introduce_person("Bea", which=2)
    check("the one pointed out has no face yet: she asks them to look up", (out.get("need_face"), f.posted), (True, []))
    claims("and to call again with the same number", out.get("tell_them"), "which=2")
    f.events[-1]["id"] = "3.5-b"
    f.library["train"].append(crop("3.5-b"))
    out = await kitchen.introduce_person("Bea", which=2)
    check("once it has, that face is filed", (out.get("remembered"), f.posted[-1][1]), ("Bea", {"training_file": crop("3.5-b")}))

    print("\nwhen it cannot be done")
    f = Frigate(); f.install()
    f.person("4.1-x", None)
    out = await house.hands(registry, "Alex").introduce_person("Marta")
    check("no face seen yet: ask them to look up", (out.get("need_face"), f.posted), (True, []))
    claims("at the camera in the corner", out.get("tell_them"), "look up at it")
    f = Frigate(); f.install()
    f.person("4.2-x", None, (crop("4.2-x"),))
    out = await house.hands(registry, None).introduce_person("Marta")
    check("nobody from the household to vouch for them: refused", (out.get("refused"), f.posted), (True, []))
    out = await house.hands(registry, "uknown", in_kitchen=("Marta",)).introduce_person("Marta")
    check("a face Frigate knows is not the household either", out.get("refused"), True)
    out = await house.hands(registry, None, in_kitchen=("Grandpa",)).introduce_person("Marta")
    check("but Nonno in view vouches, even when the voice is not known", out.get("remembered"), "Marta")
    f = Frigate(); f.install()
    f.person("4.3-x", None, (crop("4.3-x"),))
    out = await house.hands(registry, "Alex").introduce_person("Zed")
    check("a name on the never list is not filed", f.posted, [])
    check("and she is told not to claim she will know them",
          ("recognise" in out.get("tell_them", "")) and "do not say you will recognise" in out["tell_them"].lower(), True)
    out = await house.hands(registry, "Alex").introduce_person("Rosa")
    check("a name already in the library is asked about, not mixed in", (out.get("name_taken"), f.posted), (True, []))
    out = await house.hands(registry, "Alex").introduce_person("Rosa", same_person=True)
    check("the same person: filed under the existing name, not created again",
          [p for p, _ in f.posted], ["/api/faces/train/Rosa/classify"])
    f = Frigate(); f.install(); f.down = True
    out = await house.hands(registry, "Alex").introduce_person("Marta")
    claims("Frigate down says so", out.get("error"), "could not be reached")
    bedroom = tools.KitchenTools(notify=lambda **_: None, speak=lambda *_a, **_k: asyncio.sleep(0),
                                 working=lambda _: None, registry=registry, station=station("bedroom"))
    out = await bedroom.introduce_person("Marta")
    claims("in the bedroom there is no camera to learn from", out.get("tell_them"), "no camera here")

    check("introduce_person is offered", "introduce_person" in {s.name for s in kitchen.schemas()}, True)
    check("and refused after a turn too faint to be anybody", "introduce_person" in tools.CHANGES, True)

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
