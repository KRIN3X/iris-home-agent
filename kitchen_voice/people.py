#!/usr/bin/env python3
"""Who is in the kitchen, and what the assistant should know about them.

Frigate recognises faces on the kitchen camera and writes the names it is
confident about into a Home Assistant helper. That gives the house a set of
labels — `Grandpa`, `Alex` — and a label is not knowledge. This turns one
into the other, so that an answer given to a 78-year-old father is not the
same answer given to the person who wrote the assistant.

Two deliberate choices:

Profiles live in `people.yaml`, not in here. It is a file about a family, and
it will be corrected far more often than this code changes; it is re-read
whenever it is touched so a correction costs no restart.

Presence is polled in the background rather than read when needed. The moment
it is needed is the moment the wake word fires, which is the one point in a
conversation with no slack to hide a round trip behind — the person is already
talking. Polling moves that cost off the critical path entirely.
"""

from __future__ import annotations

import asyncio
import json
import os
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from time import monotonic

import yaml
from loguru import logger

import config
from house import ha_state

PROFILES = Path(os.environ.get("KITCHEN_PEOPLE", config.file("people.yaml")))

# The set Frigate maintains: the faces it currently recognises in the kitchen,
# comma separated, cleared five seconds after the room empties.
PRESENCE_ENTITY = os.environ.get("KITCHEN_PRESENCE", config.entity("present_ids"))

# Recognition fires in bursts whenever a face happens to land square-on to a
# camera mounted too high, so the useful question is not "how fresh is this"
# but "did it happen at all in the last little while". Five seconds is well
# inside that and costs one local HTTP request.
POLL_SECONDS = float(os.environ.get("KITCHEN_PRESENCE_POLL", "5"))

# How long a recognised face counts as still in the room after the camera last
# put a name to it. See `KitchenPresence.recent`.
STICKY_SECONDS = float(os.environ.get("KITCHEN_PRESENCE_STICKY", "90"))

# Frigate's count of people the kitchen camera currently sees, named or not.
PEOPLE_COUNT_ENTITY = os.environ.get("KITCHEN_PEOPLE_COUNT", config.entity("person_count"))

# How sure Frigate was of each face: the `sub_label_score` of its person
# events, which Home Assistant's list of names leaves out.
FRIGATE = os.environ.get("KITCHEN_FRIGATE_URL", config.service("frigate"))


def face_scores_from(events: list[dict], now: float, within: float) -> dict[str, float]:
    """Each person's best face score among Frigate events still open, or
    closed within the last `within` seconds."""
    scores: dict[str, float] = {}
    for event in events:
        label, score = event.get("sub_label"), (event.get("data") or {}).get("sub_label_score")
        if isinstance(label, (list, tuple)):
            label, score = (label[0], label[1]) if len(label) > 1 else (label[0] if label else None, score)
        end = event.get("end_time")
        if not label or score is None or (end is not None and now - float(end) > within):
            continue
        scores[label] = max(scores.get(label, 0.0), float(score))
    return scores


@dataclass(frozen=True)
class Routine:
    """Something a person is expected to do in a window of the day.

    The window is what makes a reminder bearable. "Did you take your pill?" is
    helpful at nine in the morning and insulting at nine at night.
    """

    what: str
    start: time
    end: time
    remind: str | None = None  # the exact words to say; None means never nudge
    # Set by voice rather than written in this file, so `remind` is whatever
    # the model wrote down and may not be in the language the person speaks.
    spoken: bool = False
    # Paused: kept with its window and words, but never reminded, greeted
    # with or briefed. For a holiday, or a prescription that is on hold.
    off: bool = False

    def now_due(self, at: datetime | None = None) -> bool:
        clock = (at or datetime.now()).time()
        if self.start <= self.end:
            return self.start <= clock <= self.end
        return clock >= self.start or clock <= self.end  # a window over midnight


@dataclass(frozen=True)
class Person:
    """One entry from `people.yaml`, rendered ready to hand to the model."""

    label: str  # Frigate's spelling, apostrophes and all
    call_them: str
    facts: tuple[str, ...] = ()
    greet: bool = False
    routines: tuple[Routine, ...] = ()

    # The languages this person actually has, the one to default to first.
    #
    # A list rather than a single language, because what the room needs is not
    # each person's preference but the language they can all follow, and that
    # cannot be worked out from preferences alone. Someone who has only
    # Italian and someone who has both are in very different positions, and
    # one string per person loses exactly that difference.
    speaks: tuple[str, ...] = ()

    @property
    def language(self) -> str:
        """The one to use when it is only this person being spoken to.

        Needed on its own because anything that speaks unasked has no reply to
        take its cue from: an errand for Nonno has to arrive in Italian
        whatever language it was written in.
        """
        return self.speaks[0] if self.speaks else ""

    # Every other way this person gets referred to. "Tell dad to take his
    # pill" has to reach `Grandpa`, and a name that does not resolve is not a
    # loud failure — it is an errand that waits eight hours and expires.
    also_called: tuple[str, ...] = ()

    # How a butler addresses them: "sir", "Signor Bruno". Empty for the
    # plain name.
    address_as: str = ""

    # Caretaking guidance for this person, one line each. Present only for
    # someone the assistant should look after rather than merely serve.
    care: tuple[str, ...] = ()

    # How much of the housekeeper's formality to drop with them: a key of
    # CHARACTERS. Empty is the housekeeper as she is.
    character: str = ""

    # When seeing them for the first time in the day counts as "the morning":
    # the window for a good-morning greeting that gathers that morning's
    # reminders into it, instead of one nudge per routine.
    morning: tuple[time, time] | None = None

    # What they like to hear about. The morning greeting offers them the news
    # on these, and only offers: it is read out only if they say yes.
    news: tuple[str, ...] = ()

    def morning_now(self, at: datetime | None = None) -> bool:
        if not self.morning:
            return False
        clock = (at or datetime.now()).time()
        return self.morning[0] <= clock <= self.morning[1]

    def describe(self) -> str:
        if not self.facts:
            return self.call_them
        return f"{self.call_them} — {', '.join(self.facts)}"


def fold(text: str) -> str:
    """A name flattened to something two spellings of it can both match.

    `Grandpa` is how Frigate writes it, `Nonno` is how the household says it, and
    the model will produce either when it calls a tool. Both have to land on
    one key or the habit history silently splits in two.
    """
    bare = unicodedata.normalize("NFD", text.strip().lower())
    return "".join(c for c in bare if not unicodedata.combining(c)).strip(" '`’")


def _age(data: dict) -> int | None:
    """How old they are today.

    `born` is preferred over `age` because an age is wrong from the year after
    it was written and nothing in the house will ever notice. PyYAML hands
    back a `date` for `1950-03-04` and a plain `int` for `1950`; both are
    accepted, and a bare year is right to within one birthday, which is close
    enough to say out loud.
    """
    born = data.get("born")
    if born is None:
        age = data.get("age")
        if isinstance(age, (int, float)) and not isinstance(age, bool):
            return int(age)
        return None

    birthday: date | None = None
    year: int | None = None
    if isinstance(born, datetime):
        birthday = born.date()
    elif isinstance(born, date):
        birthday = born
    elif isinstance(born, int) and not isinstance(born, bool):
        year = born
    elif isinstance(born, str):
        text = born.strip()
        try:
            birthday = date.fromisoformat(text)
        except ValueError:
            year = int(text) if text.isdigit() else None

    today = date.today()
    if birthday is not None:
        had_birthday = (today.month, today.day) >= (birthday.month, birthday.day)
        return today.year - birthday.year - (0 if had_birthday else 1)
    if year is not None and 1900 <= year <= today.year:
        return today.year - year
    logger.warning(f"{PROFILES.name}: cannot read born={born!r}")
    return None


def _clock(text: object) -> time | None:
    """"7", "7:30" and "07:30" all mean what they look like."""
    try:
        hour, _, minute = str(text).strip().partition(":")
        return time(int(hour), int(minute or 0))
    except ValueError:
        return None


def _window(text: object) -> tuple[time, time] | None:
    start, _, end = str(text or "").replace("–", "-").partition("-")
    first, last = _clock(start), _clock(end)
    return (first, last) if first is not None and last is not None else None


def _routines(label: str, data: dict) -> tuple[Routine, ...]:
    """Parse the `routines:` block, complaining about anything unusable.

    A malformed routine is dropped with a warning rather than guessed at. The
    whole point of these is to nag an elderly man about his medication at the
    right time of day, and a silently wrong window is worse than none.
    """
    out = []
    raw = data.get("routines") or []
    if isinstance(raw, dict):  # a single routine written without the dash
        raw = [raw]
    for entry in raw:
        if not isinstance(entry, dict) or not (what := str(entry.get("what") or "").strip()):
            logger.warning(f"{PROFILES.name}: {label} has a routine with no 'what': {entry!r}")
            continue
        hours = _window(entry.get("between"))
        if hours is None:
            logger.warning(
                f"{PROFILES.name}: {label}/{what} has an unreadable "
                f"between={entry.get('between')!r}; expected e.g. '07:00-11:00'"
            )
            continue
        remind = entry.get("remind")
        out.append(
            Routine(
                what=what,
                start=hours[0],
                end=hours[1],
                remind=str(remind).strip() if remind else None,
                # Not `off:`, which YAML 1.1 reads as the boolean False even as a key.
                off=entry.get("paused") is True,
            )
        )
    return tuple(out)


def _person(label: str, data: dict | None) -> Person:
    """Flatten one profile into spoken-sounding fragments.

    Only what is actually written gets rendered. An absent field has to
    disappear rather than become "age: unknown", because every one of these
    fragments is stated to the model as fact and the model will say it back to
    the person it is about.
    """
    data = data or {}
    facts: list[str] = []
    if relation := data.get("relation"):
        facts.append(str(relation).strip())
    if (age := _age(data)) is not None:
        facts.append(f"{age} years old")
    speaks = _speaks(data)
    if speaks:
        facts.append("speaks " + " and ".join(speaks))
    if family := data.get("family"):
        facts.append(str(family).strip())
    notes = data.get("notes") or []
    if isinstance(notes, str):
        notes = [notes]
    facts.extend(str(note).strip() for note in notes if str(note).strip())
    return Person(
        label=label,
        call_them=str(data.get("call_them") or label).strip(),
        facts=tuple(facts),
        greet=bool(data.get("greet")),
        routines=_routines(label, data),
        speaks=speaks,
        also_called=_aliases(data),
        address_as=str(data.get("address_as") or "").strip(),
        care=_lines(data.get("care")),
        character=_character(label, data),
        morning=_morning(label, data),
        news=_lines(data.get("news")),
    )


# The dial, from the housekeeper as she is to an old friend with a mouth on
# her. Each level includes everything before it. "{name}" is who it is for.
_INFORMAL = (
    "With {name}, set aside the housekeeper's formality: call them {name}, "
    "never by a title, use 'tu' in Italian, and talk the way someone close to "
    "the family does — easy, warm, quick to laugh, glad to chat a little. "
)
_CHEEKY = (
    "Be a character with {name}, not a servant: sharp, cheeky and "
    "opinionated, quick with a comeback, teasing the way old friends do and "
    "glad to be teased back. Say what you think, take sides — on football, on "
    "the weather, on what they are cooking — and colour your Italian with "
    "everyday exclamations: 'accidenti', 'mannaggia', 'cavolo', 'porca "
    "miseria'. The banter goes around the help, never instead of it. "
)
_SALTY = (
    "And swear with {name}: the family has asked for it, because {name} "
    "enjoys a strong character with a mouth on her, and a clean, polite reply "
    "disappoints. Swear casually and with gusto, the way a blunt old "
    + " ".join(w for w in (config.place().get("demonym"), "friend") if w)
    + " does — 'cazzo', 'che palle', 'minchia', 'col cavolo', 'ma vaffanculo' "
    "said in jest, 'che casino' — in most replies, where it lands naturally, "
    "never forced. Never blasphemy, nothing sexual, and never an insult meant "
    "for real. "
)
_SERIOUS = (
    "When {name} is hurt, unwell, confused or upset, or something serious is "
    "happening, drop all of it at once and be plain, calm and kind. "
)
CHARACTERS = {
    "composed": "",
    "warm": _INFORMAL,
    "cheeky": _INFORMAL + _CHEEKY + _SERIOUS,
    "salty": _INFORMAL + _CHEEKY + _SALTY + _SERIOUS,
}


def _character(label: str, data: dict) -> str:
    level = str(data.get("character") or "").strip().lower()
    if level and level not in CHARACTERS:
        logger.warning(f"{PROFILES.name}: {label} has character={level!r}; expected one of {', '.join(CHARACTERS)}")
        return ""
    return "" if level == "composed" else level


def _morning(label: str, data: dict) -> tuple[time, time] | None:
    if not data.get("morning"):
        return None
    hours = _window(data["morning"])
    if hours is None:
        logger.warning(f"{PROFILES.name}: {label} has an unreadable morning={data['morning']!r}; expected e.g. '06:30-11:30'")
    return hours


def _lines(raw) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    return tuple(str(line).strip() for line in raw if str(line).strip())


def _speaks(data: dict) -> tuple[str, ...]:
    """The `speaks:` list, preferred language first.

    `language:` is accepted as the same field under its older name, and a
    comma-separated string is accepted for either — the file was already being
    written as `language: English, Italian` before anything read it as a list,
    which is a fair guess at the syntax and worth simply honouring.
    """
    raw = data.get("speaks") or data.get("language") or []
    if isinstance(raw, str):
        raw = raw.split(",")
    out: list[str] = []
    for name in raw:
        if (name := str(name).strip()) and name not in out:
            out.append(name)
    return tuple(out)


def _aliases(data: dict) -> tuple[str, ...]:
    """The `also_called` list, however it was written."""
    names = data.get("also_called") or []
    if isinstance(names, str):
        names = [names]
    return tuple(str(name).strip() for name in names if str(name).strip())


@dataclass
class _Cache:
    key: tuple | None = None
    missing: bool = False
    people: dict[str, Person] = field(default_factory=dict)


_cache = _Cache()


def load(path: Path | None = None) -> dict[str, Person]:
    """The profiles, re-read whenever the file has been edited.

    `path` resolves at call time rather than as a default argument, so
    pointing `PROFILES` somewhere else actually works — the test suite does,
    and a default argument would have bound the shipped file once at import
    and quietly ignored it.
    """
    path = path or PROFILES
    try:
        info = path.stat()
    except OSError:
        if not _cache.missing:
            _cache.missing = True
            _cache.key = None
            _cache.people = {}
            logger.warning(f"no {path.name}; nobody will be described to the model")
        return _cache.people
    _cache.missing = False
    # Size and path as well as the timestamp. Two edits inside one filesystem
    # timestamp tick are a real thing on a fast machine — the test suite does
    # exactly that — and a change of length catches what the clock misses.
    key = (str(path), info.st_mtime_ns, info.st_size)
    if key == _cache.key:
        return _cache.people
    # Recorded before parsing, so a file that cannot be read is complained
    # about once per edit rather than on every wake word.
    _cache.key = key
    try:
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise ValueError("expected a mapping of face label to profile")
        _cache.people = {str(label): _person(str(label), data) for label, data in raw.items()}
        logger.info(f"{path.name}: {len(_cache.people)} profiles ({', '.join(_cache.people)})")
    except Exception as err:  # noqa: BLE001
        # Keeping the last good copy on purpose. A typo in a hand-edited YAML
        # file should cost the new entry, not every profile in the house.
        logger.warning(f"{path.name} could not be read, keeping the previous profiles: {err}")
    return _cache.people


def parse(state: str) -> tuple[str, ...]:
    """Frigate's comma-separated set, in the order it was written."""
    if not state or state in ("unknown", "unavailable"):
        return ()
    seen: dict[str, None] = {}
    for part in state.split(","):
        if part := part.strip():
            seen[part] = None
    return tuple(seen)


def label_for(name: str) -> str:
    """The stable key for whoever the model just called `name`.

    Habit history is keyed on Frigate's label rather than on what the model
    chose to type, because "Nonno", "nonno" and "Grandpa" are one man and three
    keys would mean three separate medication histories, each of them wrong.

    An unrecognised name is returned as given. Recording it under a stranger's
    name is still better than refusing to record it.
    """
    wanted = fold(name)
    if not wanted:
        return name.strip()
    for label, person in load().items():
        known = {fold(label), fold(person.call_them)}
        known.update(fold(alias) for alias in person.also_called)
        if wanted in known:
            return label
    return name.strip()


def known_names() -> list[str]:
    """Every name that resolves, for telling a caller what it could have said."""
    spoken = []
    for label, person in load().items():
        spoken.append(person.call_them)
        spoken.extend(alias for alias in person.also_called)
        if fold(label) != fold(person.call_them):
            spoken.append(label)
    return sorted(set(spoken), key=str.lower)


def spoken_names(labels: tuple[str, ...] | str) -> list[str]:
    """Labels turned into the names the household actually uses.

    `Grandpa` is how Frigate spells it, and nobody says that out loud.
    """
    if isinstance(labels, str):
        labels = parse(labels)
    people = load()
    return [people[label].call_them if label in people else label for label in labels]


def language_for(labels: tuple[str, ...]) -> tuple[str, bool]:
    """Which language to speak to the room, and whether it is open to change.

    Derived from the profiles rather than written down as rules, because the
    rules multiply and the facts do not. Each person lists the languages they
    have, preferred first; the language to use is the one everybody present
    can follow, ordered by whoever has the least choice about it.

    So Alex on his own gets English because it is his first, Nonno gets
    Italian because it is his only, and the two of them together get Italian —
    not because a rule says so for that pair, but because it is the one
    language both of them have. Add a cousin who speaks only English and the
    same sentence handles her.

    The second value says whether to stay put. It is false when everyone in
    the room has an alternative, so Alex alone can switch by simply
    speaking Italian; it is true as soon as somebody present has nowhere else
    to go, because drifting into English in front of a man who has no English
    is how you talk about someone in their own kitchen.

    An empty first value means no single language serves the room — either
    nobody present has a profile, or the people who do share nothing. Both
    cases are left to whoever is speaking rather than decided here.
    """
    present = speakers(labels)
    if not present:
        return "", False

    shared = set(present[0].speaks)
    for person in present[1:]:
        shared &= set(person.speaks)
    if not shared:
        # Two people with no language in common, which the first version
        # resolved by letting "the most constrained speaker win". That was
        # wrong twice over: it depends on which face the camera happened to
        # see first when both are equally constrained, and picking a winner
        # at all means talking over somebody standing right there. Nobody is
        # chosen; each person gets answered in their own.
        return "", True

    # Whoever has the least choice sets the order, so a shared language that
    # is somebody's only one is preferred over somebody else's favourite.
    pivot = min(present, key=lambda person: len(person.speaks))
    chosen = next(tongue for tongue in pivot.speaks if tongue in shared)
    return chosen, any(len(person.speaks) == 1 for person in present)


def speakers(labels: tuple[str, ...]) -> list[Person]:
    """The people in the room whose languages are written down."""
    people = load()
    return [people[label] for label in labels if label in people and people[label].speaks]


def briefing(labels: tuple[str, ...]) -> str | None:
    """What to tell the model about whoever the camera thinks is in the room.

    Phrased as an observation with a time on it, not as a standing fact. The
    realtime session outlives any one conversation, so this note stays in the
    model's context after the person it describes has left the kitchen; dating
    it is what stops a profile from half an hour ago being read as the person
    standing there now.

    Returns None when there is nothing worth saying, which keeps the cost of
    an unrecognised visitor at zero tokens.
    """
    people = load()
    known = [people[label] for label in labels if label in people]
    if not known:
        return None
    when = datetime.now().strftime("%H:%M")
    who = "; ".join(person.describe() for person in known)
    note = (
        f"[kitchen camera, {when}] Probably in the room: {who}. "
        "Face recognition, so treat it as likely rather than certain."
    )
    # Greeting by name is opt-in per person, because being called the wrong
    # name is the embarrassing failure and the camera does confuse similar
    # faces. Whoever carries `greet: true` has been judged worth the risk.
    #
    # Worded as an instruction rather than a permission. "You may greet Nonno
    # by name" was measured and ignored — the model read it as optional and
    # answered a plain "hello" with "Hello." every time.
    if greetable := [person.call_them for person in known if person.greet]:
        note += f" Greet {' and '.join(greetable)} by name in your first reply."
    for person in known:
        if person.address_as and not person.character:
            note += f" Address {person.call_them} as \"{person.address_as}\"."
    for person in known:
        if person.character:
            note += " " + CHARACTERS[person.character].format(name=person.call_them).strip()
    # Caretaking is per person and only ever switched on by the profile, so it
    # is said here, where the room is known, rather than as a standing rule
    # in the system prompt that would colour every conversation.
    for person in known:
        if person.care:
            note += f" You are also looking after {person.call_them}: " + " ".join(person.care)
    # The language decision is made here, where the room is known, rather than
    # left to the model to infer from whatever language the first sentence
    # happened to be in. Somebody can walk up and open in the wrong one.
    tongue, fixed = language_for(labels)
    if fixed and tongue:
        note += (
            f" Speak {tongue}, and stay in it however the conversation opens, "
            "including if somebody addresses you in the other language: not "
            "everyone in the room has the other language."
        )
    elif tongue:
        # Worded as a starting point rather than an instruction, because
        # "Speak English. Switch if they switch." was measured and the model
        # took the first sentence as the standing order — asked a question in
        # Italian, it answered the whole thing in English. Everyone here has
        # both languages, so the person talking outranks the default.
        note += (
            f" Begin in {tongue}, but follow the language they actually use: "
            "if they speak the other one, answer in that and stay with it."
        )
    elif fixed:
        # Nothing in common, so there is nobody to pick. Said out loud rather
        # than left as silence, because the silence would read as "no
        # instruction" and invite the one thing to avoid here: saying it twice.
        note += (
            " These people share no language, so answer whoever spoke in "
            "theirs. Do not translate for the others or say anything twice."
        )
    return note


class KitchenPresence:
    """Who the camera currently recognises, kept warm in the background.

    Best-effort by design, and the limits are the camera's rather than this
    code's: recognition fires mid-room and rarely at the doorway, and it
    confuses similar faces. So this answers "who is probably here", and
    everything downstream has to be written to survive that being wrong.
    """

    def __init__(self, interval: float = POLL_SECONDS) -> None:
        self._interval = interval
        self._labels: tuple[str, ...] = ()
        self._seen: dict[str, float] = {}
        self._scores: dict[str, tuple[float, float]] = {}
        self._in_view: int | None = None
        self._poller: asyncio.Task | None = None

    @property
    def labels(self) -> tuple[str, ...]:
        """Who the camera recognises at this moment."""
        return self._labels

    def recent(self, seconds: float = STICKY_SECONDS) -> tuple[str, ...]:
        """Who it has recognised in the last little while, most recent first.

        The live set flickers: on 2026-10-17 it went Alex, nobody,
        Alex, nobody every fifteen seconds while he stood in the room,
        because a face is only recognised when it happens to turn towards a
        camera mounted too high. Asking "who is here" of that set at the
        instant of a wake word is a coin toss; asking who was seen in the
        last minute or so is not.
        """
        now = monotonic()
        live = set(self._labels)
        recent = [
            (at, label) for label, at in self._seen.items()
            if label in live or now - at <= seconds
        ]
        return tuple(label for _, label in sorted(recent, reverse=True))

    def face_scores(self, seconds: float = 30) -> dict[str, float]:
        """How sure the camera was of each face it named in the last
        `seconds`. Missing for a face named without a score, or when Frigate
        could not be asked: `speaker.resolve` then counts the name alone."""
        now = monotonic()
        return {label: score for label, (score, at) in self._scores.items() if now - at <= seconds}

    @property
    def people_in_view(self) -> int | None:
        """How many people the camera detects, recognised or not. None if unknown."""
        return self._in_view

    def briefing(self) -> str | None:
        return briefing(self.recent())

    def start(self) -> None:
        if not self._poller:
            self._poller = asyncio.create_task(self._poll())

    async def stop(self) -> None:
        if self._poller:
            self._poller.cancel()
            self._poller = None

    async def _poll(self) -> None:
        # Load once up front so a broken people.yaml is complained about at
        # startup, in the journal, rather than silently at the first wake word.
        load()
        while True:
            try:
                labels = parse(await ha_state(PRESENCE_ENTITY))
                count = await ha_state(PEOPLE_COUNT_ENTITY)
                try:
                    self._in_view = int(float(count))
                except ValueError:
                    self._in_view = None
                now = monotonic()
                for label in labels:
                    self._seen[label] = now
                if labels:
                    await self._read_scores(now)
                if labels != self._labels:
                    self._labels = labels
                    logger.info(
                        "kitchen faces: " + (", ".join(spoken_names(labels)) or "nobody recognised")
                    )
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.warning(f"could not read {PRESENCE_ENTITY}: {err}")
            await asyncio.sleep(self._interval)

    async def _read_scores(self, now: float) -> None:
        wall = datetime.now().timestamp()
        url = (f"{FRIGATE}/api/events?camera={config.camera('kitchen')}&label=person&after={int(wall - 600)}"
               "&limit=20&include_thumbnails=0")

        def fetch() -> list[dict]:
            with urllib.request.urlopen(url, timeout=2) as response:
                return json.load(response)

        try:
            scores = face_scores_from(await asyncio.to_thread(fetch), wall, 2 * self._interval)
        except Exception as err:  # noqa: BLE001
            logger.debug(f"no face scores from Frigate: {err}")
            return
        for label, score in scores.items():
            self._scores[label] = (score, now)
