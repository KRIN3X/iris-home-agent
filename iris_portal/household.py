"""What Iris knows about the household, editable from the portal.

Three stores, each kept where the live agent already reads it, so an edit
here reaches the next wake word with no restart:

- people: kitchen_voice/people.yaml, the hand-written profiles. Edited one
  person's block at a time, as text: the file is commented throughout and a
  program that re-dumped it would strip every comment the household wrote.
  The rest of the file is left byte for byte as it was, a copy is kept in
  backups/ before every write, and a change that people.py would warn about
  (an unreadable routine window, a birth date it cannot parse) is refused
  rather than saved, because there it would be silently dropped.
- rules: the standing rules in memory.db, briefed at every wake.
- memory: the facts in memory.db that Iris picked up in conversation.

Only the owner (access.yaml) may change any of it, the same as by voice;
anyone else typing at the portal sees what Iris would tell them, and no
private note that is not their own.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import yaml
from loguru import logger

import habits
import memory
import people
import stations

HERE = Path(__file__).resolve().parent
BACKUPS = people.PROFILES.parent / "backups"
KEEP_BACKUPS = 30

# The order fields are written in, which is the order people.yaml's own
# header documents them. Anything else found in a profile is kept, after these.
FIELDS = (
    "call_them", "relation", "also_called", "greet", "born", "age", "speaks",
    "address_as", "character", "care", "family", "notes", "morning", "news", "routines",
)
TEXT = {"call_them", "relation", "address_as", "family", "morning"}
NAMES = {"also_called", "speaks"}  # short lists, written inline as [a, b]
LINES = {"care", "notes", "news"}  # long lists, one item per line
MAX_FACT_CHARS = 500


class Refused(Exception):
    """A change that is not allowed or would not survive being read back."""

    def __init__(self, message: str, status: int = 400, **extra):
        super().__init__(message)
        self.status = status
        self.extra = extra


# -- who may edit ----------------------------------------------------------------


def owner() -> str:
    return memory.people_owner()


def can_edit(operator: str) -> bool:
    return people.label_for(operator or "") == people.label_for(owner())


def _require(operator: str) -> None:
    if not can_edit(operator):
        raise Refused(f"Only {owner()} can change what Iris knows; the portal is typing as {operator}.", 403)


# -- people.yaml as text ---------------------------------------------------------

_KEY = re.compile(r"""^(?P<key>"(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^\s#'"][^:#]*?)\s*:(?:\s|$)""")


def _version(path: Path) -> str:
    info = path.stat()
    return f"{info.st_mtime_ns}-{info.st_size}"


def _blocks(text: str) -> tuple[list[str], dict[str, tuple[int, int]]]:
    """Each top-level profile's line span, [start, end), trailing blanks excluded.

    A profile runs from its key to the next line that starts in column 0,
    which is either the next key or a comment — the commented-out entries at
    the bottom of the file belong to nobody.
    """
    lines = text.splitlines(keepends=True)
    keys = []
    for i, line in enumerate(lines):
        if line[:1] in ("", " ", "\t", "#", "\n", "\r"):
            continue
        if m := _KEY.match(line):
            keys.append((i, str(yaml.safe_load(m.group("key")))))
    spans = {}
    for i, label in keys:
        end = i + 1
        while end < len(lines) and (lines[end][:1] in (" ", "\t") or not lines[end].strip()):
            end += 1
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        spans[label] = (i, end)
    return lines, spans


_QUOTE = re.compile(r"^[\d:.\- ]+$|'$")


def _scalar(value) -> str:
    # Clock windows and labels with an apostrophe in double quotes, as the
    # file writes them: "06:30" bare would be read as a sexagesimal number.
    if isinstance(value, str) and _QUOTE.search(value):
        return json.dumps(value, ensure_ascii=False)
    out = yaml.safe_dump(value, allow_unicode=True, width=10_000, default_flow_style=True).strip()
    return out.removesuffix("...").rstrip()


_FIELD = re.compile(r"^  ([A-Za-z_]+)\s*:")


def _comments(block: list[str]) -> dict[str | None, list[str]]:
    """The comment lines inside a profile, by the field each sits above."""
    anchored: dict[str | None, list[str]] = {}
    waiting: list[str] = []
    for line in block[1:]:
        if line.lstrip().startswith("#"):
            waiting.append(line.rstrip("\n"))
        elif waiting and (m := _FIELD.match(line)):
            anchored.setdefault(m.group(1), []).extend(waiting)
            waiting = []
    if waiting:
        anchored.setdefault(None, []).extend(waiting)
    return anchored


def _render(label: str, data: dict, comments: dict[str | None, list[str]] | None = None) -> str:
    """One profile in the file's own style: inline name lists, block lines."""
    comments = dict(comments or {})
    out = [f"{_scalar(label)}:"]
    for key, value in data.items():
        out.extend(comments.pop(key, []))
        if isinstance(value, list) and key in NAMES:
            out.append(f"  {key}: {_scalar(value)}")
        elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            out.append(f"  {key}:")
            for item in value:
                first = True
                for k, v in item.items():
                    out.append(f"    {'- ' if first else '  '}{k}: {_scalar(v)}")
                    first = False
        elif isinstance(value, list):
            out.append(f"  {key}:")
            out.extend(f"    - {_scalar(v)}" for v in value)
        elif isinstance(value, dict):
            body = yaml.safe_dump(value, allow_unicode=True, sort_keys=False, width=10_000)
            out.append(f"  {key}:")
            out.extend(f"    {line}" for line in body.splitlines())
        else:
            out.append(f"  {key}: {_scalar(value)}")
    for rest in comments.values():
        out.extend(rest)
    return "\n".join(out) + "\n"


def _warnings(raw: dict) -> list[str]:
    """What people.py would complain about, reading these profiles."""
    caught: list[str] = []
    sink = logger.add(lambda m: caught.append(m.record["message"]), level="WARNING", format="{message}")
    try:
        for label, data in raw.items():
            if data is not None and not isinstance(data, dict):
                caught.append(f"{label}: a profile has to be a set of fields, not {type(data).__name__}")
                continue
            people._person(str(label), data)
    finally:
        logger.remove(sink)
    return [w.replace(f"{people.PROFILES.name}: ", "") for w in caught]


def _write(text: str, version: str | None, why: str) -> str:
    path = people.PROFILES
    if version and version != _version(path):
        raise Refused("people.yaml was changed since you opened it. Reload to see the new version.", 409)
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as err:
        raise Refused(f"That is not valid YAML: {err}") from err
    if not isinstance(raw, dict):
        raise Refused("people.yaml has to be a mapping of face label to profile.")
    if problems := _warnings(raw):
        raise Refused("Iris could not read all of that, so nothing was saved.", 422, problems=problems)
    BACKUPS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    shutil.copy2(path, BACKUPS / f"people-{stamp}.yaml")
    for old in sorted(BACKUPS.glob("people-*.yaml"))[:-KEEP_BACKUPS]:
        old.unlink()
    tmp = path.with_name(f".{path.name}.portal")
    tmp.write_text(text)
    os.chmod(tmp, path.stat().st_mode & 0o777)
    os.replace(tmp, path)
    logger.info(f"people.yaml: {why} (backup people-{stamp}.yaml)")
    people.load()
    return _version(path)


# -- people as fields ----------------------------------------------------------------


def _list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split(",")
    return [s for s in (" ".join(str(v).split()) for v in value) if s]


def _born(value):
    text = str(value or "").strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise Refused(f"Born should be a year (1950) or a date (1950-03-04), not '{text}'.") from None


def _clean(form: dict, existing: dict) -> dict:
    """The form's fields as people.yaml spells them, unknown ones kept."""
    out: dict = {}
    for key in FIELDS:
        if key not in form:
            if key in existing:
                out[key] = existing[key]
            continue
        value = form[key]
        if key in TEXT:
            value = " ".join(str(value or "").split()) or None
        elif key in NAMES:
            value = _list(value) or None
        elif key in LINES:
            value = [s for s in (str(v).strip() for v in (value or [])) if s] or None
        elif key == "greet":
            value = True if value else None
        elif key == "born":
            value = _born(value)
        elif key == "age":
            value = int(value) if str(value or "").strip().isdigit() else None
        elif key == "character":
            value = str(value or "").strip().lower()
            if value and value not in people.CHARACTERS:
                raise Refused(f"Character is one of {', '.join(people.CHARACTERS)}.")
            value = value if value and value != "composed" else None
        elif key == "routines":
            rows = []
            for r in value or []:
                what = " ".join(str(r.get("what") or "").split())
                if not what:
                    continue
                row = {"what": what, "between": " ".join(str(r.get("between") or "").split())}
                if remind := " ".join(str(r.get("remind") or "").split()):
                    row["remind"] = remind
                if r.get("off") is True:
                    row["paused"] = True
                rows.append(row)
            value = rows or None
        if value is not None:
            out[key] = value
    if "born" in out:
        out.pop("age", None)
    for key, value in existing.items():
        if key not in FIELDS:
            out[key] = value
    return out


def _lines(value) -> list[str]:
    if isinstance(value, str):
        value = [value]
    return [str(v) for v in (value or [])]


def _form(label: str, data: dict | None) -> dict:
    data = data or {}
    born = data.get("born")
    return {
        "label": label,
        "call_them": data.get("call_them") or "",
        "relation": data.get("relation") or "",
        "also_called": _list(data.get("also_called")),
        "greet": bool(data.get("greet")),
        "born": born.isoformat() if isinstance(born, date) else str(born or ""),
        "age": data.get("age") if "born" not in data else None,
        "speaks": _list(data.get("speaks") or data.get("language")),
        "address_as": data.get("address_as") or "",
        "character": str(data.get("character") or "composed"),
        "care": _lines(data.get("care")),
        "family": data.get("family") or "",
        "notes": _lines(data.get("notes")),
        "morning": str(data.get("morning") or ""),
        "news": _lines(data.get("news")),
        "routines": [
            {"what": str(r.get("what") or ""), "between": str(r.get("between") or ""), "remind": str(r.get("remind") or ""), "off": r.get("paused") is True}
            for r in (data.get("routines") or []) if isinstance(r, dict)
        ],
        "other": sorted(k for k in data if k not in FIELDS and k != "language"),
    }


def _faces() -> list[str]:
    try:
        import errands

        return sorted(errands.recognisable())
    except Exception:  # noqa: BLE001
        return []


def people_view(operator: str) -> dict:
    path = people.PROFILES
    text = path.read_text()
    raw = yaml.safe_load(text) or {}
    _, spans = _blocks(text)
    profiles = people.load()
    out = []
    for label, data in raw.items():
        label = str(label)
        person = profiles.get(label)
        out.append({
            **_form(label, data),
            "says": person.describe() if person else "",
            "spoken_routines": [
                {"what": r["what"], "between": f"{r['start']}-{r['finish']}", "remind": r["remind"] or "", "set_by": r["set_by"], "at": r["at"], "off": bool(r.get("off"))}
                for r in habits._spoken_routines(label)
            ],
            "editable": label in spans,
        })
    faces = _faces()
    return {
        "people": out,
        "faces": faces,
        "unprofiled": [f for f in faces if f not in raw],
        "characters": list(people.CHARACTERS),
        "version": _version(path),
        "path": str(path),
        "structured": set(spans) == {str(k) for k in raw},
        "can_edit": can_edit(operator),
        "owner": owner(),
    }


def save_person(operator: str, label: str, form: dict, version: str, new: bool) -> dict:
    _require(operator)
    label = " ".join((label or "").split())
    if not label:
        raise Refused("A person needs a label: the name Frigate's face library uses.")
    text = people.PROFILES.read_text()
    raw = yaml.safe_load(text) or {}
    lines, spans = _blocks(text)
    if new and label in raw:
        raise Refused(f"There is already a profile for {label}.", 409)
    if not new and label not in spans:
        raise Refused(f"No profile for {label} that the portal can edit; use the file editor.", 404)
    data = _clean(form, {} if new else (raw.get(label) or {}))
    block = _render(label, data, None if new else _comments(lines[slice(*spans[label])]))
    if new:
        last = max((end for _, end in spans.values()), default=len(lines))
        head, tail = "".join(lines[:last]).rstrip("\n"), "".join(lines[last:]).lstrip("\n")
        text = f"{head}\n\n{block}" + (f"\n{tail}" if tail else "")
    else:
        start, end = spans[label]
        text = "".join(lines[:start]) + block + "".join(lines[end:])
    if (yaml.safe_load(text) or {}).get(label) != (yaml.safe_load(block) or {}).get(label):
        raise Refused("That profile would not read back the way it was written; nothing was saved.", 500)
    version = _write(text, version, f"{'added' if new else 'updated'} {label}")
    return {"ok": True, "version": version, "label": label}


def delete_person(operator: str, label: str, version: str) -> dict:
    _require(operator)
    text = people.PROFILES.read_text()
    lines, spans = _blocks(text)
    if label not in spans:
        raise Refused(f"No profile for {label}.", 404)
    start, end = spans[label]
    while end < len(lines) and not lines[end].strip():
        end += 1
    text = "".join(lines[:start]) + "".join(lines[end:])
    return {"ok": True, "version": _write(text, version, f"removed {label}")}


def raw_people(operator: str) -> dict:
    return {"text": people.PROFILES.read_text(), "version": _version(people.PROFILES), "can_edit": can_edit(operator)}


def save_raw_people(operator: str, text: str, version: str) -> dict:
    _require(operator)
    if not text.endswith("\n"):
        text += "\n"
    return {"ok": True, "version": _write(text, version, "edited as text")}


def switch_routine(operator: str, label: str, what: str, off: bool, spoken: bool, version: str | None) -> dict:
    """Pause or resume one routine, touching nothing else in the profile."""
    _require(operator)
    off = off is True
    if spoken:
        out = habits.pause_routine(label, what, off)
        if not out.get("ok"):
            raise Refused(out.get("error") or "No such routine.", 404)
        return {"ok": True, "off": off, "version": _version(people.PROFILES)}
    text = people.PROFILES.read_text()
    raw = yaml.safe_load(text) or {}
    lines, spans = _blocks(text)
    if label not in spans:
        raise Refused(f"No profile for {label} that the portal can edit.", 404)
    data = raw.get(label) or {}
    routines = _form(label, data)["routines"]
    hit = [r for r in routines if r["what"].lower() == " ".join((what or "").split()).lower()]
    if not hit:
        raise Refused(f"{label} has no routine called “{what}” in people.yaml.", 404)
    for r in hit:
        r["off"] = off
    block = _render(label, _clean({"routines": routines}, data), _comments(lines[slice(*spans[label])]))
    start, end = spans[label]
    text = "".join(lines[:start]) + block + "".join(lines[end:])
    version = _write(text, version, f"{'paused' if off else 'resumed'} {label} / {what}")
    return {"ok": True, "off": off, "version": version}


def drop_spoken_routine(operator: str, label: str, what: str) -> dict:
    _require(operator)
    out = habits.drop_routine(label, what)
    if not out.get("ok"):
        raise Refused(out.get("error") or out.get("note") or "No such routine.")
    return out


# -- rules -------------------------------------------------------------------------------


def _station_names() -> dict[str, str]:
    return {s.id: s.name for s in stations.all_stations().values()}


def rules_view(operator: str) -> dict:
    names = _station_names()
    return {
        "rules": [{**r, "where": names.get(r["station"], "everywhere") if r["station"] else "everywhere"} for r in memory.list_rules()],
        "stations": names,
        "max_rules": memory.MAX_RULES,
        "max_chars": memory.MAX_RULE_CHARS,
        "can_edit": can_edit(operator),
        "owner": owner(),
    }


def _station(value: str) -> str:
    value = (value or "").strip().lower()
    if value and value not in _station_names():
        raise Refused(f"There is no station '{value}'.")
    return value


def add_rule(operator: str, rule: str, station: str) -> dict:
    _require(operator)
    out = memory.add_rule(rule, f"{operator} (portal)", _station(station))
    if "error" in out:
        raise Refused(out["error"])
    return out


def update_rule(operator: str, rid: int, rule: str, station: str) -> dict:
    _require(operator)
    rule, station = " ".join((rule or "").split()), _station(station)
    if not rule:
        raise Refused("A rule needs some words; delete it instead.")
    if len(rule) > memory.MAX_RULE_CHARS:
        raise Refused(f"Too long for a standing rule; keep it under {memory.MAX_RULE_CHARS} characters.")
    with closing(memory._connect()) as db, db:
        if not db.execute("SELECT 1 FROM rules WHERE id = ?", (rid,)).fetchone():
            raise Refused("No such rule.", 404)
        if db.execute("SELECT 1 FROM rules WHERE lower(rule) = lower(?) AND station = ? AND id != ?", (rule, station, rid)).fetchone():
            raise Refused("That rule is already set.", 409)
        db.execute("UPDATE rules SET rule = ?, station = ? WHERE id = ?", (rule, station, rid))
    logger.info(f"house rule #{rid} edited by {operator} (portal): {rule!r}")
    return {"ok": True}


def delete_rule(operator: str, rid: int) -> dict:
    _require(operator)
    out = memory.drop_rule(str(rid))
    if not out.get("ok"):
        raise Refused(out.get("note", "No such rule."), 404)
    return out


# -- memory ------------------------------------------------------------------------------


def memory_view(operator: str) -> dict:
    me = people.label_for(operator or "")
    editor = can_edit(operator)
    with closing(memory._connect()) as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM facts ORDER BY person, at DESC")]
    profiles = people.load()
    facts = []
    for r in rows:
        hidden = bool(r["private"]) and not editor and r["person"] != me
        facts.append({
            **r,
            "private": bool(r["private"]),
            "fact": "" if hidden else r["fact"],
            "hidden": hidden,
            "name": profiles[r["person"]].call_them if r["person"] in profiles else r["person"],
        })
    who = list(profiles) + sorted({r["person"] for r in rows} - set(profiles))
    return {
        "facts": facts,
        "people": [{"label": p, "name": profiles[p].call_them if p in profiles else p} for p in who],
        "brief": memory.BRIEF_FACTS,
        "can_edit": editor,
        "owner": owner(),
    }


def _fact(text: str) -> str:
    text = " ".join((text or "").split())
    if not text:
        raise Refused("What should Iris remember?")
    if len(text) > MAX_FACT_CHARS:
        raise Refused(f"Keep a fact under {MAX_FACT_CHARS} characters; split it into two.")
    return text


def add_fact(operator: str, person: str, fact: str, private: bool) -> dict:
    _require(operator)
    label = people.label_for(person or "")
    if not label:
        raise Refused("Who is it about?")
    out = memory._blocking_remember(label, _fact(fact), f"{operator} (portal)", bool(private))
    logger.info(f"memory: {label}{' (private)' if private else ''} added by {operator} (portal)")
    return out


def update_fact(operator: str, fid: int, person: str, fact: str, private: bool) -> dict:
    _require(operator)
    label = people.label_for(person or "")
    if not label:
        raise Refused("Who is it about?")
    fact = _fact(fact)
    with closing(memory._connect()) as db, db:
        if not db.execute("SELECT 1 FROM facts WHERE id = ?", (fid,)).fetchone():
            raise Refused("No such fact.", 404)
        db.execute("UPDATE facts SET person = ?, fact = ?, private = ? WHERE id = ?", (label, fact, int(bool(private)), fid))
    logger.info(f"memory #{fid} ({label}) edited by {operator} (portal)")
    return {"ok": True}


def delete_fact(operator: str, fid: int) -> dict:
    _require(operator)
    with closing(memory._connect()) as db, db:
        if not db.execute("DELETE FROM facts WHERE id = ?", (fid,)).rowcount:
            raise Refused("No such fact.", 404)
    logger.info(f"memory #{fid} forgotten by {operator} (portal)")
    return {"ok": True}

