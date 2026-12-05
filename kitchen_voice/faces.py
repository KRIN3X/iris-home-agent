"""Putting a name to a new face in the kitchen, in Frigate's face library.

When somebody from the household introduces a newcomer, the person to name is
whoever the kitchen camera sees that Frigate cannot. That is rarely a
stranger: over the week to 2026-12-04, two thirds of kitchen person events had
no name, mostly because no face was seen (the camera is high in a corner), and
of the unnamed ones with a face crop about half were Frigate's own
below-threshold guess at somebody it knows. So an unnamed person counts as new
only after three checks fail: Frigate's guess when it saved the crop, Frigate
recognising the crop again now, and a vision model comparing it with the faces
already in the library.

Frigate keeps the face crops it could not name (`/api/faces` "train", file
names `<event id>-<time>-<best guess>-<score>.webp`), so naming somebody is
filing their crops under the name, which is how its own UI does it.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

import config
import situation

FRIGATE = os.environ.get("KITCHEN_FRIGATE_URL", config.service("frigate"))
CAMERA = os.environ.get("KITCHEN_FACE_CAMERA", config.camera("kitchen"))
# Names never to be filed, one per line. On the server only: it is not in the
# repository, and nobody is told why a name is on it.
NEVER = Path(os.environ.get("KITCHEN_NEVER_REMEMBER", config.file("never_remember.txt")))
# A person event that ended this recently still counts as somebody here.
HERE_SECONDS = float(os.environ.get("KITCHEN_FACE_HERE", "8"))
# A guess or a fresh recognition at least this sure is somebody already known.
KNOWN_SCORE = float(os.environ.get("KITCHEN_FACE_KNOWN", "0.6"))
# Crops filed for a new name: enough for Frigate to learn from, few enough to
# be the best of them.
FILE_CROPS = 6
REFERENCES = 2
CHECK_CROPS = 2
RECOGNIZE_CROPS = 3
TILE = 160


@dataclass
class Seen:
    """One person the camera is tracking now."""
    event: str
    name: str | None = None
    crops: list[str] = field(default_factory=list)
    guess: tuple[str, float] | None = None
    known_as: str | None = None
    how: str = ""
    # Whom a vision model took them for. Too unreliable on this camera to
    # settle anything, so it only means a person asks.
    might_be: str | None = None


# -- Frigate ----------------------------------------------------------------

def _get_json(path: str, timeout: float = 10):
    with urllib.request.urlopen(FRIGATE + path, timeout=timeout) as reply:
        return json.load(reply)


def _get_bytes(path: str, timeout: float = 10) -> bytes:
    with urllib.request.urlopen(FRIGATE + path, timeout=timeout) as reply:
        return reply.read()


def _post_json(path: str, body: dict | None = None, timeout: float = 15):
    request = urllib.request.Request(
        FRIGATE + path, data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        text = reply.read()
    return json.loads(text) if text else {}


def _recognize(image: bytes, timeout: float = 15) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"face.webp\"\r\n"
        "Content-Type: image/webp\r\n\r\n"
    ).encode() + image + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        FRIGATE + "/api/faces/recognize", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def _crop_path(name: str, file: str) -> str:
    return f"/clips/faces/{urllib.parse.quote(name)}/{urllib.parse.quote(file)}"


def _parse(file: str) -> tuple[str, str, float] | None:
    """(event id, best guess, score) from a training crop's file name."""
    parts = file.rsplit(".", 1)[0].split("-")
    if len(parts) < 5:
        return None
    try:
        return "-".join(parts[:2]), "-".join(parts[3:-1]), float(parts[-1])
    except ValueError:
        return None


def library() -> dict[str, list[str]]:
    """Frigate's face library: name -> image files, plus "train"."""
    return _get_json("/api/faces")


def known(faces: dict[str, list[str]]) -> list[str]:
    return [name for name in faces if name != "train"]


def here(faces: dict[str, list[str]], now: float | None = None) -> list[Seen]:
    """The people the camera is tracking now, with their face crops."""
    now = now or time.time()
    events = _get_json(
        f"/api/events?cameras={CAMERA}&labels=person&limit=40&after={int(now - 3600)}&include_thumbnails=0"
    )
    crops: dict[str, list[tuple[str, str, float]]] = {}
    for file in faces.get("train", []):
        if parsed := _parse(file):
            crops.setdefault(parsed[0], []).append((file, parsed[1], parsed[2]))
    out = []
    for event in events:
        end = event.get("end_time")
        if end is not None and now - float(end) > HERE_SECONDS:
            continue
        label = event.get("sub_label")
        if isinstance(label, (list, tuple)):
            label = label[0] if label else None
        mine = sorted(crops.get(event["id"], []), key=lambda c: c[0], reverse=True)
        best = max(mine, key=lambda c: c[2]) if mine else None
        out.append(Seen(
            event=event["id"],
            name=label or None,
            crops=[c[0] for c in mine],
            guess=(best[1], best[2]) if best else None,
        ))
    return out


# -- telling a hiccup from a stranger ---------------------------------------

def _tile(image: bytes, label: str) -> np.ndarray:
    picture = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        picture = np.zeros((TILE, TILE, 3), np.uint8)
    picture = cv2.resize(picture, (TILE, TILE))
    cv2.rectangle(picture, (0, 0), (44, 30), (0, 0, 0), -1)
    cv2.putText(picture, label, (4, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return picture


def _sheet(tiles: list[np.ndarray], per_row: int = 6) -> bytes:
    rows = []
    for i in range(0, len(tiles), per_row):
        row = tiles[i:i + per_row]
        row += [np.zeros_like(tiles[0])] * (per_row - len(row))
        rows.append(np.hstack(row))
    return cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def _compare(crop: bytes, faces: dict[str, list[str]], names: list[str]) -> str | None:
    """Whether a vision model is sure the crop is one of `names`."""
    tiles, owners = [_tile(crop, "X")], {}
    for name in names:
        for file in sorted(faces.get(name, []), reverse=True)[:REFERENCES]:
            try:
                image = _get_bytes(_crop_path(name, file))
            except Exception:  # noqa: BLE001
                continue
            number = str(len(owners) + 1)
            owners[number] = name
            tiles.append(_tile(image, number))
    if not owners:
        return None
    answer = situation.ask_eye(
        _sheet(tiles),
        "Face X was just seen by a home camera. The numbered faces are people the house "
        "already knows, some of them more than once. Is X clearly the same person as one "
        "of the numbered faces? Judge the face itself, not the lighting or the angle. "
        'Reply with JSON only: {"match": the number, or null if X is nobody here or you '
        'cannot tell, "sure": true or false}.',
        True, 30, "high",
    )
    try:
        verdict = json.loads(answer)
    except (TypeError, ValueError):
        return None
    if verdict.get("sure") is True and str(verdict.get("match")) in owners:
        return owners[str(verdict["match"])]
    return None


def recheck(person: Seen, faces: dict[str, list[str]], present: tuple[str, ...] = ()) -> Seen:
    """Settle whether an unnamed person is somebody already known."""
    names = known(faces)
    if person.guess and person.guess[0] in names and person.guess[1] >= KNOWN_SCORE:
        person.known_as, person.how = person.guess[0], f"Frigate's guess, {person.guess[1]:.2f}"
        return person
    crops = []
    for file in person.crops[:RECOGNIZE_CROPS]:
        try:
            crops.append(_get_bytes(_crop_path("train", file)))
        except Exception as err:  # noqa: BLE001
            logger.warning(f"faces: no crop {file}: {err}")
    for crop in crops:
        try:
            again = _recognize(crop)
        except Exception as err:  # noqa: BLE001
            logger.debug(f"faces: Frigate could not recognise a crop of {person.event}: {err}")
            continue
        if again.get("success") and again.get("face_name") in names and float(again.get("score") or 0) >= KNOWN_SCORE:
            person.known_as, person.how = again["face_name"], f"recognised again, {float(again['score']):.2f}"
            return person
    # People Frigate has already named in the room are not candidates, and a
    # vision model's word counts only when two different crops agree.
    candidates = [n for n in names if n not in present]
    verdicts = []
    for crop in crops[:CHECK_CROPS]:
        try:
            verdicts.append(_compare(crop, faces, candidates))
        except Exception as err:  # noqa: BLE001
            logger.warning(f"faces: the vision check failed for {person.event}: {err}")
            verdicts.append(None)
    if verdicts and verdicts[0] and len(set(verdicts)) == 1 and (len(verdicts) > 1 or len(crops) == 1):
        person.might_be = verdicts[0]
    return person


def describe(people: list[Seen]) -> list[str]:
    """A few words each for telling several people apart, from the event snapshots."""
    tiles = []
    for i, person in enumerate(people, 1):
        try:
            image = _get_bytes(f"/api/events/{person.event}/snapshot.jpg?crop=1&height=300")
        except Exception:  # noqa: BLE001
            image = b""
        tiles.append(_tile(image, str(i)))
    answer = situation.ask_eye(
        _sheet(tiles, per_row=len(tiles)),
        "Each numbered picture is one person in a home kitchen. For each, give five to eight "
        "plain words a host could use to point them out across the room: clothing colours, "
        "hair, glasses, a beard. No guesses at names, age or anything else. "
        'Reply with JSON only: {"1": "...", "2": "...", ...}.',
        True, 30, "auto",
    )
    try:
        said = json.loads(answer)
    except (TypeError, ValueError):
        said = {}
    return [str(said.get(str(i)) or f"person {i}") for i in range(1, len(people) + 1)]


# -- naming -------------------------------------------------------------------

def fold(text: str) -> str:
    bare = unicodedata.normalize("NFD", (text or "").lower())
    return " ".join("".join(c for c in bare if not unicodedata.combining(c)).split())


def never(name: str) -> bool:
    try:
        lines = NEVER.read_text().splitlines()
    except OSError:
        return False
    wanted = fold(name)
    return any(fold(line) and (fold(line) == wanted or fold(line) in wanted.split()) for line in lines
               if not line.strip().startswith("#"))


def clean(name: str) -> str:
    """A name as Frigate should file it: letters, spaces, apostrophes, hyphens."""
    kept = re.sub(r"[^\w '\-]", "", name or "", flags=re.UNICODE).strip()
    return " ".join(part[:1].upper() + part[1:] for part in kept.split())[:40]


def file_under(name: str, person: Seen, faces: dict[str, list[str]]) -> int:
    """File the person's crops under `name`, creating it if it is new."""
    if name not in faces:
        _post_json(f"/api/faces/{urllib.parse.quote(name)}/create")
    filed = 0
    for crop in person.crops[:FILE_CROPS]:
        try:
            _post_json(f"/api/faces/train/{urllib.parse.quote(name)}/classify", {"training_file": crop})
            filed += 1
        except Exception as err:  # noqa: BLE001
            logger.warning(f"faces: could not file {crop} under {name}: {err}")
    logger.info(f"faces: filed {filed} crops of event {person.event} under {name}")
    return filed


async def strangers(present: tuple[str, ...] = ()) -> tuple[dict, list[Seen], list[Seen], list[Seen]]:
    """The library, who is here, the unnamed with a face nobody knows, and the
    unnamed whose face has not been seen."""
    faces = await asyncio.to_thread(library)
    people = await asyncio.to_thread(here, faces)
    named = tuple({*present, *(p.name for p in people if p.name)})
    unnamed = [p for p in people if not p.name]
    checked = await asyncio.gather(*(asyncio.to_thread(recheck, p, faces, named) for p in unnamed))
    for person in checked:
        if person.known_as:
            logger.info(f"faces: unnamed {person.event} is {person.known_as} ({person.how})")
    new = [p for p in checked if not p.known_as and p.crops]
    faceless = [p for p in checked if not p.known_as and not p.crops]
    return faces, people, new, faceless
