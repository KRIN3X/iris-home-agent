#!/usr/bin/env python3
"""What the kitchen assistant can actually do.

Until now it could only talk. Asked for a timer it apologised, which is a poor
showing for something sitting on a kitchen counter.

Every capability here is an explicit, narrow tool rather than a general "call
any Home Assistant service" escape hatch. That is deliberate: a spoken sentence
is an untrusted input arriving over an open microphone, and the blast radius of
a misheard one should be a wrong channel on the TV, not a wiped configuration.

Devices are controlled by room, under `access.yaml`: Alex may use
anything, anyone else — including a voice the assistant cannot place — only
the kitchen and the upstairs bedroom. Who is speaking comes from `identify`,
which the pipeline wires to the voice-and-camera speaker identification.

Two of these are slow by nature — the camera and the Hermes agent — so the
system prompt tells the model to say something before it calls them. The rest
return in well under a second.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from loguru import logger

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams

import calendars
import config
import conversations
import devices
import errands
import faces
import habits
import memory
import music
import outbox
import people
import roles
import situation
import snapshots
import stations
import wake_takes
from house import HERMES, ha_call, ha_state, http_error_detail, secret, voice_id, web_search
from people import spoken_names
from situation import ask_eye, grab_frame
from speaker import MIN_SAMPLES, Speaker, VoiceTap, at_station
from stations import KITCHEN, Station

# The Frigate camera that watches the room, not the Echo Show's selfie camera.
# It is wide-angle, always on and has night vision, so it is the better eye for
# "what do you see" — the device's own camera only ever faces whoever is
# standing at the display, and grabbing a frame from it takes over the screen.
#
# Read straight from Frigate rather than through camera.snapshot: one local
# request of ~30 ms against a service call, a file write inside the Home
# Assistant container and a read back from the bind mount.
FRAME = os.environ.get(
    "KITCHEN_LOOK_URL", f"{config.service('frigate')}/api/{config.camera('kitchen')}/latest.jpg?height=720&quality=85"
)
CAMERA = os.environ.get("KITCHEN_CAMERA", config.entity("camera"))
# Nonno's room upstairs (Frigate `grandpa_room`). Alex's alone: offered
# only where whoever is talking is always him (a station whose `speaker` is the
# owner, the portal typed as him), so no other conversation is even told it
# exists.
UPSTAIRS_FRAME = os.environ.get(
    "KITCHEN_UPSTAIRS_LOOK_URL",
    f"{config.service('frigate')}/api/{config.camera('private')}/latest.jpg?height=720&quality=85"
    if config.camera("private") else "",
)
SNAPSHOT_IN_HA = "/config/www/kitchen_latest.jpg"
SNAPSHOT_ON_HOST = (config.path("ha_www") or Path("/nonexistent")) / "kitchen_latest.jpg"
ALERT_PHOTO = Path(os.environ.get("KITCHEN_ALERT_PHOTO", "/tmp/kitchen_alert.jpg"))

SHOPPING_LIST = config.entity("shopping_list")
CITY = config.city()

# Hermes is a full agent: its tool loop was measured at 10-31 s, against 0.65 s
# for a plain spoken reply. That is why it is one tool of last resort rather
# than the brain, and why the ceiling is generous.
HERMES_TIMEOUT = float(os.environ.get("KITCHEN_HERMES_TIMEOUT", "40"))

# Words that mean "the person talking", for remember/recall.
_ME = {"me", "myself", "i", "io", "me stesso", "me stessa", "mine"}

UNKNOWN = Speaker(None, "unknown", "speaker identification is not running")
VOICE_TEACHING = {"learn_voice", "next_voice_sentence", "finish_voice_lesson", "correct_speaker"}

# How long a read-back errand waits for its yes.
ERRAND_DRAFT_SECONDS = 180
# How long after it a new conversation is still told the yes never came.
ERRAND_UNFINISHED_SECONDS = 600

# Asked while the person waits, so it has to be quick. Flash-Lite judged the
# 2026-10-30 cases in about 0.6 s, against 2-6 s for Flash with thinking off.
# It got them right once told that "Alexa" may begin what was heard.
ERRAND_SENSE_MODEL = os.environ.get(
    "KITCHEN_SENSE_MODEL",
    "gemini-flash-lite-latest" if conversations.PROVIDER == "gemini" else conversations.MODEL,
)

ERRAND_SENSE = (
    "Iris, the voice assistant in a family home, was just asked to pass something "
    "on later. Speech recognition at a far microphone garbles words, and she can "
    "take one person for another. 'Alexa' is the word that wakes her, so it may "
    "begin what was heard; that is normal. The household speaks English and "
    "Italian. Decide whether this is a coherent request she can act on as "
    "written.\n\n"
    "Speaker, as identified (may be wrong): {sender}\n"
    "For: {recipient}\n"
    "What she would pass on: {message}\n"
    "Their words as heard: {heard}\n\n"
    "Not sensible when: the message is garbled, a fragment or has no clear meaning; "
    "it does not follow from the words heard; the words heard do not ask for "
    "anything to be passed on; or it is a message to the speaker themselves "
    "that is not a reminder. A short, plain message is fine. Judge only whether "
    "it is coherent, never whether it is polite, delicate or suitable: health, "
    f"the body, accidents and looking after {roles.ELDER + ', the elderly ' + roles.ELDER_RELATION if roles.ELDER else 'the elderly'}, are "
    "ordinary family business, said as plainly as they like. Reply with JSON only: "
    '{{"sensible": true or false, "why": "when not sensible, one short sentence for '
    "Iris: what the words heard ask for, and where the message differs, such as "
    'who it is about or who should do it; never about tone or wording"}}'
)


def errand_makes_sense(sender: str, recipient: str, message: str, heard: str) -> tuple[bool, str]:
    """A second opinion, from a text model, on whether an errand is coherent.
    Unavailable, it does not block: the read-back still stands between a
    misheard request and the queue."""
    try:
        answer = conversations._chat(
            ERRAND_SENSE.format(
                sender=sender, recipient=recipient, message=message, heard=heard or "(not given)"
            ),
            timeout=6,
            model=ERRAND_SENSE_MODEL,
        )
        verdict = json.loads(answer[answer.index("{"): answer.rindex("}") + 1])
        return bool(verdict.get("sensible", True)), str(verdict.get("why", "")).strip()
    except Exception as err:  # noqa: BLE001
        logger.warning(f"errand sense check unavailable: {err}")
        return True, ""


# The tools that change something, refused straight after a turn too faint to
# be anybody talking (VoiceTap.faint): on 2026-10-31 a Danacol was recorded
# from words Gemini made up out of an empty kitchen. Never alert_family, since
# a call for help from the far end of the house is faint as well.
CHANGES = frozenset({
    "play_music", "music_control", "set_timer", "cancel_timer", "control_device",
    "add_to_shopping_list", "add_to_calendar", "record_habit", "set_routine", "drop_routine",
    "remind_of_event",
    "remember", "forget_fact", "learn_voice", "introduce_person", "correct_speaker", "record_wake_word",
    "delete_wake_recordings", roles.MESSAGE_TOOL, "errand_reply", "set_house_rule",
    "drop_house_rule", "leave_errand", "ask_hermes",
})
INAUDIBLE = {
    "refused": True,
    "reason": "Nothing audible was said: what came before this was too faint to be anybody "
    "talking, so it was not done. Say nothing, and do not try again unless somebody asks clearly.",
}


# A duration on its own, in a language the household does not speak, is the
# television: on 2026-11-01 "3 horas" set a three-hour timer on the S9.
TIMER_WORDS = re.compile(
    r"\b(timer|minut\w*|min|hours?|ora|ore|oretta|mezz'?ora|second\w*|quarto|"
    r"sveglia|alarm|remind\w*|ricord\w*)\b",
    re.IGNORECASE,
)

# A device is only switched when somebody asked for one. On 2026-11-06 she
# turned the upstairs TV off twice, and its volume to 20, while the kitchen
# was talking about a puzzle and a morning tablet.
DEVICE_WORDS = re.compile(
    r"\b(tv|tiv[uù]|tele\w*|televisor\w*|bravia|luc[ei]|lights?|lamp\w*|abat-?jour|"
    r"accend\w*|acces[aoie]|spegn\w*|spen[gt]\w*|turn\w*|switch\w*|volume|alz\w*|abbass\w*|"
    r"louder|quieter|mute|muto|silenzi\w*|canal[ei]|channels?|ventilator\w*|fans?|"
    r"riscaldament\w*|heating|termostat\w*|thermostat|caldaia|tapparell\w*|blinds?|"
    r"serrand\w*|cass[ae]|speakers?|condizionator\w*|stufa|on|off|"
    r"youtube|video\w*|trailers?|filmat\w*|websites?|sito|pagina)\b",
    re.IGNORECASE,
)
ASKED_WAIT = 1.5

# A tool that has failed this many times within FAIL_WINDOW seconds is refused
# until it has rested that long. On 2026-11-29 at 13:33, asked for a trailer
# on the TV she had no way to show, Iris called music_control 90 times in 40
# seconds with actions she made up, each one "Unknown action".
FAIL_LIMIT = 3
FAIL_WINDOW = 30.0

# How long a "which of these is Marco?" stays answerable.
PENDING_FACES = 180.0
INTRODUCE_YOURSELF = (
    "First welcome {name} and introduce yourself, since you have just met: your name, and "
    "in a sentence what you do around this house, picked from what your tools do (timers, "
    "music, the televisions and lights, the shopping list, reminders and messages, keeping "
    "an eye on things). Do it with playful, self-deprecating humour, more than your usual "
    "manner: a housekeeper who lives in a screen and knows it. Short, in the language being "
    "spoken. "
)

# What she says about timers, checked against what is running. On 2026-11-01
# she told Alex there was no timer straight after check_timers returned
# one, then said she had cancelled it without calling cancel_timer.
_TIMER = r"\btimer\b"
_GONE = (
    r"\b(cancel+ed|stopped|removed|deleted|cleared|got rid of|turned off|switched off|"
    r"annullat[oaie]|cancellat[oaie]|fermat[oaie]|tolt[oaie]|eliminat[oaie]|rimoss[oaie]|spent[oaie])\b"
)
CLAIMS_CANCELLED = re.compile(
    rf"{_GONE}[^,.;]{{0,20}}{_TIMER}|{_TIMER}[^,.;]{{0,20}}{_GONE}", re.IGNORECASE
)
CLAIMS_NONE = re.compile(
    r"\b(no|any)\s+(running\s+|active\s+)?timers?\b|\bnessun\s+timer\b"
    r"|\bnon\s+(ci sono|c'è|vedo)\b[^.?!]{0,20}\btimer",
    re.IGNORECASE,
)
_NEGATED = re.compile(r"\b(not|non|never|mai|still|ancora)\b|n't\b", re.IGNORECASE)
# And what she says she has set: on 2026-11-03 "Sveglia impostata!" and
# "sveglia alle 8! Te la metto subito", with no tool called either time.
CLOCK_THING = re.compile(r"\b(sveglia|alarm|timer)\b", re.IGNORECASE)
CLAIMS_SET = re.compile(
    r"\b(impostat[aoie]|programmat[aoie]|attivat[aoie]|mess[aoie]|te la metto|te lo metto|"
    r"la imposto|lo imposto|set|started|starting now|I'll set|I've set)\b",
    re.IGNORECASE,
)
# How long after cancel_timer ran her saying so is just her saying so.
CLAIM_WINDOW = 30.0


@dataclass
class Timer:
    label: str
    ends_at: float  # time.monotonic()
    task: asyncio.Task


class KitchenTools:
    """The assistant's hands.

    `notify` sends a message to the display; `speak` makes the assistant say
    something nobody asked for, which is how a finished timer announces itself;
    `working` tells the pipeline that a tool is running, so the microphone can
    be held shut until it returns; `identify` says who is talking; `close`
    ends the conversation once the reply being given has been said.
    """

    # When alert_family last ran (monotonic), for the distress net.
    alerted_at = float("-inf")

    def __init__(
        self,
        notify: Callable[..., None],
        speak: Callable[[str], Awaitable[None]],
        working: Callable[[bool], None],
        identify: Callable[[], Awaitable[Speaker]] | None = None,
        registry: devices.Registry | None = None,
        in_kitchen: Callable[[], tuple[str, ...]] | None = None,
        station: Station = KITCHEN,
        voices: VoiceTap | None = None,
        close: Callable[[], None] | None = None,
        takes: wake_takes.Recorder | None = None,
    ) -> None:
        self._notify = notify
        self._speak = speak
        self._working = working
        self._identify = identify
        self._registry = registry or devices.Registry()
        self._in_kitchen = in_kitchen or (lambda: ())
        self._station = station
        self._voices = voices
        self._close = close or (lambda: None)
        self._takes = takes
        self._timers: dict[str, Timer] = {}
        self._timer_tool_at = float("-inf")
        self._corrected_at = float("-inf")
        # What the person has just said, and her question if they are answering
        # one; set by each session. None lets every device call through.
        self.asked: Callable[[], str] | None = None
        # The errand read back and awaiting a yes: (recipient label, monotonic, message).
        self._errand_draft: tuple[str, float, str] | None = None
        self._draft_mentioned: float | None = None
        # When each tool last failed, for FAIL_LIMIT.
        self._failures: dict[str, list[float]] = {}
        self._introduced: set[str] = set()
        self._pending_faces: tuple[float, list] | None = None
        self._filed_faces: dict[str, str] = {}

    @property
    def here(self) -> str:
        """The area this station's device stands in."""
        return self._station.area

    def attach(
        self,
        notify: Callable[..., None],
        speak: Callable[[str], Awaitable[None]],
        working: Callable[[bool], None],
        identify: Callable[[], Awaitable[Speaker]] | None = None,
        in_kitchen: Callable[[], tuple[str, ...]] | None = None,
        voices: VoiceTap | None = None,
        close: Callable[[], None] | None = None,
        takes: wake_takes.Recorder | None = None,
    ) -> None:
        """Point at a new session's display without losing state.

        Reloading the page tears the WebRTC session down and builds another,
        which would otherwise take every running timer with it — and a kitchen
        timer that quietly dies when the screen refreshes is worse than no
        timer at all. The countdown tasks live in the process, so they only
        need re-pointing at the new display.
        """
        self._notify = notify
        self._speak = speak
        self._working = working
        if identify:
            self._identify = identify
        if in_kitchen:
            self._in_kitchen = in_kitchen
        if voices:
            self._voices = voices
        if close:
            self._close = close
        if takes:
            self._takes = takes
        self.publish()

    @property
    def registry(self) -> devices.Registry:
        return self._registry

    async def _who(self) -> Speaker:
        heard = UNKNOWN
        if self._identify:
            try:
                heard = await self._identify()
            except Exception as err:  # noqa: BLE001
                logger.warning(f"could not tell who is speaking: {err}")
        if self._station.speaker:
            return at_station(heard, self._station.speaker, self._station.name)
        return heard

    @staticmethod
    def _name(label: str | None) -> str | None:
        return spoken_names((label,))[0] if label else None

    # -- timers ---------------------------------------------------------------
    #
    # Deliberately server-side rather than in the page, so that the assistant
    # can be asked how long is left, and so a timer set by voice and one set by
    # the display's button are the same object. The page only draws what it is
    # told and makes the noise.

    @property
    def timers_running(self) -> int:
        """Timers live only in this process, so a restart would lose them."""
        return len(self._timers)

    def publish(self) -> None:
        now = time.monotonic()
        self._notify(
            timers=[
                {"label": t.label, "left": max(0, round(t.ends_at - now))}
                for t in sorted(self._timers.values(), key=lambda t: t.ends_at)
            ]
        )

    async def _ring(self, label: str, seconds: float) -> None:
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            return
        self._timers.pop(label, None)
        self.publish()
        self._notify(timer_done=label)
        await self._speak(
            f"The {label} timer has just finished. Announce that now, in one short "
            "spoken sentence, and say nothing else."
        )

    async def set_timer(
        self, minutes: float, label: str = "", heard: str = "", confirmed: bool = False
    ) -> dict:
        self._timer_tool_at = time.monotonic()
        label = (label or self._station.id).strip().lower()
        seconds = minutes * 60
        if seconds <= 0 or seconds > 12 * 3600:
            return {
                "error": (
                    "Timers must be between a few seconds and twelve hours. To remind "
                    "somebody at a clock time or on another day, use leave_errand: person "
                    "'me', when the day and time, at this device."
                )
            }
        if heard and not confirmed and not TIMER_WORDS.search(heard):
            logger.info(f"timer not set: {heard!r} does not ask for one")
            return {
                "refused": True,
                "reason": (
                    f"Not set: {heard!r} does not ask for a timer in English or Italian, so "
                    "it is probably the television. If somebody could have meant it, ask "
                    f"them in a few words whether they want a timer of {minutes:g} minutes, "
                    "and call set_timer again with confirmed true only once they say yes. "
                    "Otherwise say nothing."
                ),
            }

        if existing := self._timers.pop(label, None):
            existing.task.cancel()

        task = asyncio.create_task(self._ring(label, seconds))
        self._timers[label] = Timer(label, time.monotonic() + seconds, task)
        self.publish()
        logger.info(f"timer '{label}' set for {minutes} min")
        return {"ok": True, "label": label, "minutes": minutes}

    async def cancel_timer(self, label: str = "") -> dict:
        self._timer_tool_at = time.monotonic()
        label = (label or "").strip().lower()
        if not self._timers:
            return {"error": "There are no timers running."}

        # With a single timer running, "cancel the timer" should not have to
        # guess its name.
        if not label and len(self._timers) == 1:
            label = next(iter(self._timers))
        if label not in self._timers:
            return {"error": f"No timer called {label}.", "running": list(self._timers)}

        self._timers.pop(label).task.cancel()
        self.publish()
        return {"ok": True, "cancelled": label}

    async def check_timers(self) -> dict:
        now = time.monotonic()
        return {
            "timers": [
                {"label": t.label, "seconds_left": max(0, round(t.ends_at - now))}
                for t in sorted(self._timers.values(), key=lambda t: t.ends_at)
            ]
        }

    def _running(self) -> str:
        now = time.monotonic()
        parts = []
        for t in sorted(self._timers.values(), key=lambda t: t.ends_at):
            left = max(0, round(t.ends_at - now))
            hours, rest = divmod(left, 3600)
            clock = f"{hours} h {rest // 60} min" if hours else f"{rest // 60} min {rest % 60} s"
            parts.append(f"'{t.label}' {clock} left")
        return ", ".join(parts)

    def timers_note(self) -> str | None:
        """The timers running here, for the notes at wake, so that whether one
        is running never rests on her reading check_timers right."""
        if not self._timers:
            return None
        return f"[timers running here, shown on this display: {self._running()}]"

    def check_claim(self, said: str) -> str | None:
        """Hold what she just said about timers to what is running.

        A claimed cancel with no cancel_timer behind it is made true when only
        one timer is running, since she has already told them it is gone;
        otherwise, and for a denial or a timer or alarm said to be set when
        none was, returns what to tell her to correct."""
        if time.monotonic() - self._timer_tool_at < CLAIM_WINDOW:
            return None
        if time.monotonic() - self._corrected_at < CLAIM_WINDOW:
            return None
        statements = [s for s in re.split(r"(?<=[.!?])\s+", said) if s and not s.rstrip().endswith("?")]
        things = {m.lower() for s in statements for m in CLOCK_THING.findall(s)}
        if (
            things
            and any(CLAIMS_SET.search(s) for s in statements)
            and not any(
                _NEGATED.search(s) or re.search(r"\b(no|nessun\w*)\b", s, re.IGNORECASE)
                for s in statements if CLOCK_THING.search(s)
            )
            # With a timer running, "the timer is set" is true.
            and not (self._timers and things == {"timer"})
        ):
            self._corrected_at = time.monotonic()
            logger.warning(f"timers: said a {'/'.join(sorted(things))} was set without set_timer; telling her")
            return (
                "You said a timer or alarm is set, but nothing was: set_timer was never "
                "called. There is no alarm clock here; a timer rings on this display, up to "
                "twelve hours ahead. Say so in one short sentence, and if they want one, ask "
                "how long or for when, then call set_timer."
            )
        if not self._timers:
            return None
        if any(CLAIMS_CANCELLED.search(s) and not _NEGATED.search(s) for s in statements):
            self._corrected_at = time.monotonic()
            if len(self._timers) == 1:
                label = next(iter(self._timers))
                logger.warning(f"timer '{label}': said it was cancelled without cancel_timer; cancelling it")
                self._timers.pop(label).task.cancel()
                self.publish()
                return None
            logger.warning("timers: said one was cancelled without cancel_timer; telling her")
            return (
                "You said a timer was cancelled, but cancel_timer was never called, so "
                f"these are all still running: {self._running()}. Call cancel_timer now "
                "for the one they meant, or ask which in a few words, and do not apologise at length."
            )
        if any(CLAIMS_NONE.search(s) for s in statements):
            self._corrected_at = time.monotonic()
            logger.warning(f"timers: said there were none while {self._running()}; telling her")
            return (
                f"You said there is no timer, but there is: {self._running()}, counting down "
                "on this display. Correct yourself in one short sentence."
            )
        return None

    # -- the house ------------------------------------------------------------

    async def house_conditions(self, room: str = "") -> dict:
        """Sensor readings by the room they are really in.

        The old version called the CO2 meter's readings "kitchen temperature".
        The meter is in Alex's bedroom, so every answer about how warm the
        kitchen was described a different floor.
        """
        rules = devices.policy()
        wanted = rules.room_from_text(room, self.here) if room else None
        rooms: dict[str, dict] = {}
        for sensor in await self._registry.sensors():
            if wanted and sensor.area != wanted:
                continue
            key = devices.READINGS.get(sensor.attributes.get("device_class", ""))
            if not key or not sensor.reachable:
                continue
            try:
                value: float | str = round(float(sensor.state), 1)
            except ValueError:
                value = sensor.state
            rooms.setdefault(rules.room_name(sensor.area), {})[key] = value

        readings = {
            "people_in_the_house": config.entity("house_occupancy"),
            "someone_in_the_kitchen": config.entity("occupancy"),
            "sun": "sun.sun",
            "sunset": config.entity("sunset"),
        }
        values = await asyncio.gather(*(ha_state(e) for e in readings.values()))
        conditions: dict = dict(zip(readings, values))
        conditions["readings_by_room"] = rooms or "no temperature or air sensors there"
        conditions["you_are_in"] = rules.room_name(self.here)
        if not wanted or wanted == KITCHEN.area:
            # Frigate's label is not a name anybody says out loud — "Grandpa",
            # with the apostrophe — and this value goes straight into an answer.
            conditions["recognized_in_the_kitchen"] = (
                ", ".join(spoken_names(self._in_kitchen())) or "nobody recognized"
            )
        if not any(rules.room_name(self.here) == name for name in rooms):
            conditions["note"] = (
                f"There is no temperature sensor in {rules.room_name(self.here)}; "
                "say which room a reading is from."
            )
        conditions["televisions"] = [
            d.spoken(rules) for d in await self._registry.devices() if d.domain == "media_player"
        ]
        if watch := situation.running():
            conditions["kitchen_camera_last_hours"] = watch.activity() or "nobody seen"
            conditions["recent_changes"] = watch.recent_changes() or "none noticed"
            if motion := watch.motion():
                conditions["kitchen_movement"] = motion
        return conditions

    async def list_devices(self, room: str = "") -> dict:
        rules = devices.policy()
        who = await self._who()
        wanted = rules.room_from_text(room, self.here) if room else None
        listed = []
        for device in await self._registry.devices():
            if wanted and device.area != wanted:
                continue
            listed.append({**device.spoken(rules), "speaker_may_control": rules.allowed(device.area, who.label)})
        return {
            "devices": listed or "nothing controllable there",
            "speaker": self._name(who.label) or "not identified",
            "rule": (
                f"{rules.owner} may control everything; anyone else only devices in "
                + " and ".join(rules.room_name(a) for a in rules.shared) + "."
            ),
        }

    async def _not_asked(self) -> dict | None:
        """A refusal when nothing said lately asks for a device. The words of a
        turn can land just after the model has acted on it, so they get
        ASKED_WAIT to arrive."""
        if self.asked is None:
            return None
        waited = 0.0
        while not DEVICE_WORDS.search(said := self.asked()):
            if waited >= ASKED_WAIT:
                logger.info(f"device: refused, nobody asked for one (heard {said[-120:]!r})")
                return {
                    "refused": True,
                    "reason": (
                        "Nobody asked for a device to be switched or changed. Do not touch "
                        "devices on your own; if you think one should be, ask first and act "
                        "only on their answer. Do not say you did anything."
                    ),
                }
            await asyncio.sleep(0.25)
            waited += 0.25
        return None

    async def control_device(
        self,
        device: str,
        action: str,
        value: float | None = None,
        room: str = "",
        what: str = "",
        channel: int | None = None,
    ) -> dict:
        if refusal := await self._not_asked():
            return refusal
        who = await self._who()
        if action in devices.CHANNEL_ACTIONS and channel is not None:
            value = channel
        return await devices.control(
            self._registry, device, action, value, room, who.label, self._name(who.label), self.here, what
        )

    async def add_to_shopping_list(self, items: list[str]) -> dict:
        for item in items:
            await ha_call("todo", "add_item", {"entity_id": SHOPPING_LIST, "item": item})
        return {"ok": True, "added": items}

    async def read_shopping_list(self) -> dict:
        result = await ha_call("todo", "get_items", {"entity_id": SHOPPING_LIST}, response=True)
        items = result["service_response"][SHOPPING_LIST]["items"]
        return {"items": [i["summary"] for i in items if i.get("status") != "completed"]}

    # -- music ----------------------------------------------------------------

    @property
    def music(self) -> music.Music | None:
        """This station's speaker, if it has one."""
        return music.for_player(self._station.player) if self._station.player else None

    async def play_music(self, query: str, kind: str | None = None, artist: str | None = None) -> dict:
        speaker = self.music
        if not speaker:
            return {"error": f"There is no speaker for music in {self._station.name}."}
        if why := await speaker.ready():
            return {"error": f"Music cannot play: {why}."}
        item = await speaker.find(query, kind or None, artist or None)
        if not item:
            # Spotify's rate limiter answers a burst of searches with nothing
            # at all, which is not the same as there being nothing.
            return {
                "error": f"Nothing was found for {query!r}. The music service sometimes "
                "refuses for a minute when asked too often, so it may be worth asking again."
            }
        speaker.queue(item)
        self._close()
        return {
            "found": music.describe(item),
            "kind": item.get("media_type"),
            "starts": "as soon as you have finished this reply; the conversation closes with it",
        }

    async def music_control(self, action: str, value: float | None = None) -> dict:
        speaker = self.music
        if not speaker:
            return {"error": f"There is no speaker for music in {self._station.name}."}
        result = await speaker.control(action, value)
        if result.get("starts"):
            self._close()
        return result

    # -- the eye --------------------------------------------------------------

    async def _frame(self) -> bytes:
        try:
            return await asyncio.to_thread(grab_frame, FRAME)
        except Exception as err:  # noqa: BLE001
            # Frigate down is not the camera down: Home Assistant can still
            # take a snapshot through its own integration.
            logger.warning(f"no frame from Frigate ({err}); asking Home Assistant")
            await ha_call("camera", "snapshot", {"entity_id": CAMERA, "filename": SNAPSHOT_IN_HA})
            return await asyncio.to_thread(SNAPSHOT_ON_HOST.read_bytes)

    async def look_at_kitchen(self, question: str = "") -> dict:
        """Take a fresh frame and have a vision model describe it."""
        image = await self._frame()
        prompt = question or "What do you see? Who is there, and what are they doing?"
        saw = await asyncio.to_thread(
            ask_eye,
            image,
            "This is a live frame from the kitchen camera, mounted high in a corner. "
            f"{prompt} Answer in one or two short spoken sentences, with no markdown. "
            "Do not guess at names.",
            False,
            30,
            "auto",
        )
        return {"saw": saw}

    async def introduce_person(self, name: str, which: int | None = None, same_person: bool = False) -> dict:
        """Remember a newcomer's face under the name they were introduced by."""
        spoken = faces.clean(name)
        if not spoken:
            return {"error": "Which name? Ask them."}
        first = faces.fold(spoken) not in self._introduced
        self._introduced.add(faces.fold(spoken))
        hello = INTRODUCE_YOURSELF.format(name=spoken) if first else ""
        if not self._station.camera:
            return {"tell_them": hello + f"There is no camera here, so you cannot learn {spoken}'s face; that is done in the kitchen."}
        household = set(people.load())
        who = await self._who()
        present = tuple(self._in_kitchen())
        introducer = who.label if who.label in household else next((p for p in present if p in household), None)
        if not introducer:
            return {
                "refused": True,
                "tell_them": hello + "Only somebody from the household can introduce a new face, and you cannot "
                "tell that anyone from the household is here, so do not say you will recognise them.",
            }
        if faces.never(spoken):
            logger.info("faces: introduced by a name that is not to be remembered; nothing filed")
            return {"tell_them": hello + "Do not say you will recognise them, and say nothing about faces."}
        try:
            library, _, new, faceless = await faces.strangers(present)
        except Exception as err:  # noqa: BLE001
            logger.warning(f"faces: the face library could not be read: {err}")
            return {"error": f"The camera's face library could not be reached ({http_error_detail(err)}).",
                    "tell_them": hello}

        unnamed = new + faceless
        pending = self._pending_faces
        if which is not None and pending and time.monotonic() - pending[0] < PENDING_FACES:
            if not 1 <= which <= len(pending[1]):
                return {"error": f"which is 1 to {len(pending[1])}."}
            asked = pending[1][which - 1]
            if asked.event in self._filed_faces:
                return {"error": f"Number {which} was already remembered as {self._filed_faces[asked.event]}."}
            person = next((p for p in unnamed if p.event == asked.event), asked)
            if not person.crops:
                return {
                    "need_face": True,
                    "tell_them": f"The camera has not caught {spoken}'s face yet: it is high in the corner. Ask "
                    f"{spoken}, playfully, to look up at it for a couple of seconds, then call introduce_person "
                    f"again with which={which}.",
                }
        elif len(unnamed) == 1 and new and not new[0].might_be:
            person = new[0]
        elif unnamed:
            if len(unnamed) == 1 and faceless:
                return {
                    "need_face": True,
                    "tell_them": hello + f"The camera has not caught {spoken}'s face yet: it is high in the corner. "
                    "Ask them, playfully, to look up at it for a couple of seconds, then call introduce_person again.",
                }
            looks = await asyncio.to_thread(faces.describe, unnamed)
            self._pending_faces = (time.monotonic(), unnamed)
            listed = []
            for i, (seen, text) in enumerate(zip(unnamed, looks), 1):
                entry = {"which": i, "looks": text}
                if seen.might_be:
                    entry["might_be"] = self._name(seen.might_be)
                listed.append(entry)
            ask = (
                f"The camera is not certain that this is {spoken}. Ask them to confirm"
                if len(unnamed) == 1 else
                f"The camera sees {len(unnamed)} people it cannot put a name to. Ask which of them is {spoken}"
            )
            return {
                "who_is_who": listed,
                "tell_them": hello + ask + ", pointing them out by how they look, with a light touch; where "
                "might_be is given, the camera half-thinks that one is somebody it knows, so you may ask "
                "about that too. Then call introduce_person again with which. Never read these out as a list.",
            }
        else:
            return {
                "nobody_new": True,
                "tell_them": hello + "Everyone the camera can see is somebody it already knows. If they are "
                "new, they may be out of its view: ask them to step further into the kitchen, then try again.",
            }

        names = faces.known(library)
        if spoken in names and not same_person:
            return {
                "name_taken": True,
                "tell_them": f"The house already knows a {spoken}. Ask whether this is the same person; if "
                "so, call again with same_person, and if not, ask for a surname or a nickname to tell them apart.",
            }
        filed = await asyncio.to_thread(faces.file_under, spoken, person, library)
        if not filed:
            return {"error": f"{spoken}'s face could not be saved.", "tell_them": hello}
        self._filed_faces[person.event] = spoken
        by = self._name(introducer)
        logger.info(f"faces: {by} introduced {spoken}; {filed} crops filed")
        asyncio.create_task(outbox.tell_owner(
            f"🙂 {self._station.label} — {by} introduced {spoken}; Iris will recognise them from now on "
            f"({filed} face picture{'' if filed == 1 else 's'} in Frigate)."
        ))
        return {
            "remembered": spoken,
            "tell_them": hello + f"You will recognise {spoken} from now on; you may say so, lightly.",
        }

    def method(self, name: str):
        """The method behind a tool name; the owner's message tool is named after them."""
        return getattr(self, "message_owner" if name == roles.MESSAGE_TOOL else name, None)

    def _owners_station(self) -> bool:
        return bool(self._station.speaker) and self._station.speaker == devices.policy().owner

    async def look_upstairs(self, question: str = "") -> dict:
        """A fresh frame from the camera in Nonno's room, for the owner only."""
        if not UPSTAIRS_FRAME or not self._owners_station() or (await self._who()).label != devices.policy().owner:
            return {"error": "That is not something you can do here."}
        image = await asyncio.to_thread(grab_frame, UPSTAIRS_FRAME)
        prompt = question or "What do you see? Is anybody there, and what are they doing?"
        saw = await asyncio.to_thread(
            ask_eye,
            image,
            "This is a live frame from the camera in the upstairs bedroom, where an elderly "
            "man sleeps; at night it is a black-and-white infrared picture. "
            f"{prompt} Answer in one or two short spoken sentences, with no markdown. "
            "Do not guess at names.",
            False,
            30,
            "auto",
        )
        return {"saw": saw}

    async def look_here(self, question: str = "") -> dict:
        """One frame from this device's front-camera stream, for a vision model.

        The page shows the stream and counts down when told to; it never opens
        the camera, which the phone's streaming app holds (snapshots.py).
        """
        if not self._station.front_camera:
            return {"error": f"There is no camera on {self._station.device}."}
        urls = snapshots.sources(self._station)
        if not urls:
            return {"error": f"The camera on {self._station.device} is not set up to stream."}
        token, watch = snapshots.begin(urls)
        self._notify(look={"token": token})
        shot = False
        try:
            await asyncio.to_thread(watch.settled.wait, snapshots.WAKE)
            if not watch.count:
                return {"error": (
                    f"The camera on {self._station.device} did not start"
                    + (f" ({watch.error})" if watch.error else "")
                    + ". Its camera app may have been closed."
                )}
            self._notify(look={"token": token, "count": snapshots.COUNTDOWN})
            await asyncio.sleep(snapshots.COUNTDOWN)
            image = await asyncio.to_thread(watch.still)
            shot = True
        finally:
            snapshots.end(token)
            self._notify(look={"token": token, "done": True, "shot": shot})
        prompt = question or "What do you see?"
        saw = await asyncio.to_thread(
            ask_eye,
            image,
            f"This is a frame just taken from the front camera of {self._station.device}, "
            "which faces the person talking to you; they may be holding something up "
            f"to it. {prompt} Answer in a few short spoken sentences, with no markdown. "
            "Read any text exactly. Do not guess at names.",
            False,
            30,
            "high",
        )
        return {"saw": saw}

    # -- habits ---------------------------------------------------------------
    #
    # Separate from ask_hermes on purpose. Hermes is the household's general
    # memory and reaching it takes seconds; this is one small local table
    # answering one narrow question — has he taken it today — fast enough to
    # use in the middle of a sentence.

    async def record_habit(self, who: str, what: str, note: str = "") -> dict:
        return await habits.record(who, what, note or None)

    async def check_habit(self, who: str = "", what: str = "", days: int = 14) -> dict:
        events = await habits.history(who or None, what or None, days=days)
        if not events:
            return {"found": 0, "note": "Nothing recorded for that."}
        today = date.today()
        return {
            "found": len(events),
            "most_recent": events[0]["at"],
            "done_today": datetime.fromisoformat(events[0]["at"]).date() == today,
            # Spoken names, because this goes straight into an answer and
            # Frigate's "Grandpa" is not something to say out loud.
            "events": [
                {
                    "who": spoken_names((event["person"],))[0],
                    "what": event["what"],
                    "at": event["at"],
                    **({"note": event["note"]} if event["note"] else {}),
                }
                for event in events
            ],
        }

    async def _routine_owner(self, person: str) -> tuple[str | None, dict | None]:
        """Whose routine this is, and a refusal unless the speaker may change it.

        Alex may set anyone's. Anyone else only their own, and only once
        their voice is known: a routine makes the assistant speak to someone
        unasked, so a stranger's word is not enough to start it.
        """
        who = await self._who()
        subject = people.label_for(self._about(person, who) or "")
        owner = devices.policy().owner
        if not subject:
            return None, {"error": "I am not sure who is speaking, so ask whose routine it is."}
        if who.label == owner or (who.known and who.label == subject):
            return subject, None
        why = "I am not sure who is speaking" if not who.known else f"that is {self._name(who.label)}"
        return None, {
            "refused": True,
            "reason": f"Only {self._name(owner)} or {self._name(subject)} can change {self._name(subject)}'s routines, and {why}.",
        }

    async def set_routine(self, person: str, what: str, between: str, remind: str = "") -> dict:
        subject, refused = await self._routine_owner(person)
        if refused:
            return refused
        who = await self._who()
        result = await asyncio.to_thread(
            habits.set_routine, subject, what, between, remind, self._name(who.label)
        )
        if result.get("ok"):
            result["for"] = self._name(subject)
            result["tell_them"] = (
                f"Set. Every day between {result['between']} "
                + (
                    f"you will remind {result['for']} in the kitchen if nothing is recorded yet."
                    if result["reminds"]
                    else "it is tracked, with no reminder."
                )
            )
        return result

    async def remind_of_event(self, person: str, what: str, remind: str, on: str, how: str,
                              days: list[str] | None = None) -> dict:
        subject, refused = await self._routine_owner(person)
        if refused:
            return refused
        who = await self._who()
        result = await asyncio.to_thread(
            habits.set_dated, subject, what, remind, on, how, days, self._name(who.label)
        )
        if result.get("ok"):
            result["for"] = self._name(subject)
            result["tell_them"] = (
                f"Set: {result['for']} will be reminded {result['when']}, in the good morning or "
                f"the first time they come into the kitchen that day, and not after the day "
                f"itself ({result['event']}). Say the date back so they can correct it."
            )
        return result

    async def list_routines(self, person: str = "") -> dict:
        who = await self._who()
        subject = self._about(person, who) if person else ""
        rows = await asyncio.to_thread(habits.list_routines, subject or "")
        coming = await asyncio.to_thread(habits.list_dated, subject or "")
        for row in rows + coming:
            row["who"] = self._name(row["who"])
        return {"routines": rows or "none set", "coming_events": coming or "none set"}

    async def drop_routine(self, person: str, what: str) -> dict:
        subject, refused = await self._routine_owner(person)
        if refused:
            return refused
        result = await asyncio.to_thread(habits.drop_routine, subject, what)
        if result.get("error") and (dated := await asyncio.to_thread(habits.drop_dated, subject, what)):
            result = dated
        if result.get("for"):
            result["for"] = self._name(result["for"])
        return result

    # -- memory and identity --------------------------------------------------

    def _about(self, about: str, who: Speaker) -> str | None:
        """Who a fact is about; "me" is whoever is talking, if that is known."""
        if " ".join((about or "").lower().split()) in _ME:
            return who.label
        return about

    async def who_is_speaking(self) -> dict:
        who = await self._who()
        if not who.known:
            return {"known": False, "why": who.detail}
        return {"known": True, "name": self._name(who.label), "by": who.source, "detail": who.detail}

    async def recall_earlier(self) -> dict:
        """The last conversations here, for whoever was in them: never for an
        unknown voice, nor with somebody about who was not in them."""
        who = await self._who()
        present = (who.label, *self._in_kitchen()) if self._station.camera else (who.label,)
        earlier = await asyncio.to_thread(
            conversations.recall_text, self._station.id, tuple(dict.fromkeys(present))
        ) if who.known else ""
        if not earlier:
            return {
                "earlier": None,
                "tell_them": "There is nothing from earlier that you can go by: say so, and ask what they mean.",
            }
        return {
            "earlier": earlier,
            "tell_them": (
                "Carry on from this. It is over and anything left unfinished in it was not "
                "done: an errand that was read back but not agreed is not queued. Never "
                "repeat it to anyone who was not in it."
            ),
        }

    # Teaching voices. Only the owner may, because a voice is what lets him
    # into his bedroom's devices: "I'm Alex" from anyone would otherwise
    # be the whole of the lock. Every lesson and correction is also reported
    # to him on WhatsApp, so a voice taught while somebody passed for him
    # would not go unnoticed.

    def _tell_owner(self, text: str) -> None:
        asyncio.create_task(outbox.tell_owner(f"🎙️ {self._station.label} — {text}"))

    async def _lesson_over(self, report: dict) -> None:
        self._notify(voice_lesson=None)
        person, teacher = self._name(report["person"]), self._name(report["teacher"])
        whose = "your own voice" if report["person"] == report["teacher"] else f"{person}'s voice"
        if report.get("discarded"):
            text = f"a lesson in {whose} was thrown away: {report['discarded']}."
        elif report.get("learned"):
            count = report["samples_now"]
            by = "" if report["person"] == report["teacher"] else f", taught by {teacher}"
            text = (
                f"learnt {whose} from {report['learned']} sentence(s){by}. "
                f"{count} samples now" + ("." if report["in_use"] else f"; it is used from {MIN_SAMPLES}.")
            )
        else:
            text = f"a lesson in {whose} ended with nothing usable."
        if report.get("refused"):
            text += f" Left out {report['refused']}: {'; '.join(report['why_refused'])}."
        self._tell_owner(text)

    async def _corrected(self, report: dict) -> None:
        person, teacher = self._name(report["person"]), self._name(report["teacher"])
        was = self._name(report.get("was_taken_for")) or "nobody in particular"
        moved = f", and took it out of {self._name(report['moved_from'])}'s voice" if report.get("moved_from") else ""
        self._tell_owner(
            f"{teacher} said the last speaker was {person} (I had taken them for {was}). "
            f"Added that sentence to {person}'s voice{moved}; {report['samples_now']} samples now."
        )

    async def learn_voice(self, person: str, language: str = "", start_over: bool = False) -> dict:
        if refused := await self._owner_only("teach me a voice"):
            return refused
        if not self._voices:
            return {"error": "Voice recognition is not running here."}
        owner = devices.policy().owner
        label = people.label_for(self._about(person, Speaker(owner, "voice")) or owner)
        if label == owner:
            # The voice that opens his bedroom. Added to only while he is
            # recognised by his voice or at his own station, never on the
            # camera's word, and never wiped by a lesson.
            if (await self._who()).source not in ("voice", "station"):
                return {
                    "refused": True,
                    "reason": f"I can only train {self._name(owner)}'s own voice when I recognise "
                    "him by voice already, not just by the camera.",
                }
            start_over = False
        language = (language or self._station.language or "en").strip().lower()[:2]
        result = self._voices.start_lesson(
            label, owner, bool(start_over), on_over=self._lesson_over, language=language
        )
        if "error" in result:
            return result
        result["person"] = self._name(label)
        self._show_sentence(result)
        result["do_now"] = (
            f"Tell them in a few words that they will read {result['of']} short sentences aloud, "
            "one at a time, which are also on the screen, at their normal voice and distance. "
            f"Then read out the first one: \"{result['read_this']}\", and wait. It is only a "
            "sentence to read: never answer it or act on it. Once they have read it, call "
            "next_voice_sentence. Anyone else should stay quiet meanwhile."
        )
        return result

    def _show_sentence(self, result: dict) -> None:
        self._notify(voice_lesson={
            "sentence": result["read_this"], "number": result["number"],
            "of": result["of"], "language": result["language"],
        })

    async def next_voice_sentence(self, read_it: bool = True) -> dict:
        # Anyone may move it on, like finishing it: each reading is vetted
        # against the voice itself.
        if not self._voices:
            return {"error": "Voice recognition is not running here."}
        report = dict(await self._voices.next_sentence(bool(read_it)))
        for key in ("person", "teacher"):
            if report.get(key):
                report[key] = self._name(report[key])
        if report.get("done"):
            report["do_now"] = "That was the last one. Tell them in a few words how it went."
        elif report.get("read_this"):
            self._show_sentence(report)
            again = "Ask them to read the same one again" if report.get("same_sentence_again") else "Read out the next one"
            report["do_now"] = (
                f"{again}: \"{report['read_this']}\", and wait; a word on the last one only if it "
                "was not kept. Once they have read it, call next_voice_sentence."
            )
        return report

    async def finish_voice_lesson(self) -> dict:
        # Anyone may end it, the learner included: what it keeps has been
        # vetted sentence by sentence already.
        if not self._voices:
            return {"error": "Voice recognition is not running here."}
        report = dict(await self._voices.finish_lesson())
        for key in ("person", "teacher"):
            if report.get(key):
                report[key] = self._name(report[key])
        return report

    # Recording the wake word (wake_takes): a person saying "Iris" a few times,
    # kept only until the next training of the wake word has used it.

    def _show_take(self, number: int, of: int) -> None:
        self._notify(voice_lesson={
            "sentence": "Iris", "number": number, "of": of,
            "language": self._station.language or "en", "say": True,
        })

    async def _takes_over(self, report: dict) -> None:
        self._notify(voice_lesson=None)
        person = self._name(report["person"])
        if not report["kept"]:
            self._tell_owner(f"a wake word recording of {person} ended with nothing kept.")
            return
        self._tell_owner(
            f"recorded {person} saying \"Iris\" {report['kept']} time(s) for training the wake word; "
            f"the model in use caught {report['caught_by_the_current_model']} of them. Kept until "
            f"the next training, at most {wake_takes.KEEP_DAYS} days."
        )

    async def record_wake_word(self, person: str = "me") -> dict:
        who = await self._who()
        owner = devices.policy().owner
        label = people.label_for(self._about(person, who if who.known else Speaker(owner, "voice")) or owner)
        # On 2026-11-22 Alex asked six times for Nonno's takes, sitting
        # next to him in the kitchen, and was refused every time: the far
        # microphone could not tell his voice from Rosa's, and the one turn
        # it placed was Nonno's. So the person being recorded may start their
        # own, and an unplaced voice may while Alex is in view.
        seen = self._in_kitchen() if self._station.camera else ()
        if not (who.label in (owner, label) or (not who.known and owner in seen)):
            why = "I am not sure who is speaking" if not who.known else f"that is {self._name(who.label)}"
            return {
                "refused": True,
                "reason": (
                    f"Only {self._name(owner)}, or {self._name(label)} for their own, can start "
                    f"recording someone saying my name, and {why}."
                ),
            }
        if not self._takes:
            return {"error": "Recording the wake word is not available here."}
        result = self._takes.start(label, on_over=self._takes_over)
        self._show_take(result["number"], result["of"])
        result["person"] = self._name(label)
        result["do_now"] = (
            f"Tell them in a few words that they will say your name, Iris, {result['of']} times, "
            "the way they would call you, from where they usually stand, waiting each time for "
            "you to say 'again'; it is on the screen. Then wait in silence. Each time they have "
            "said it, call next_wake_word: never answer your name itself."
        )
        return result

    async def next_wake_word(self, said_it: bool = True) -> dict:
        if not self._takes:
            return {"error": "Recording the wake word is not available here."}
        report = dict(await self._takes.next(bool(said_it)))
        if report.get("person"):
            report["person"] = self._name(report["person"])
        if report.get("done"):
            report["do_now"] = (
                "That was the last one. Thank them in a few words, and say the recordings "
                "are kept only until your name is next trained."
            )
        elif report.get("number"):
            self._show_take(report["number"], report["of"])
            report["do_now"] = (
                "Say only 'again' in their language ('Ancora'), and wait"
                + ("" if report["last"] == "kept" else f"; first a word on why that one was not kept ({report['last']})")
                + ". Once they have said it, call next_wake_word."
            )
        return report

    async def finish_wake_recording(self) -> dict:
        # Anyone may stop it, the person being recorded first of all.
        if not self._takes:
            return {"error": "Recording the wake word is not available here."}
        report = dict(await self._takes.finish("they asked to stop"))
        if report.get("person"):
            report["person"] = self._name(report["person"])
        return report

    async def delete_wake_recordings(self, person: str = "me") -> dict:
        who = await self._who()
        owner = devices.policy().owner
        label = self._about(person or "me", who)
        label = people.label_for(label) if label else None
        if not label:
            return {"error": "Whose recordings? I am not sure who is speaking."}
        if who.label not in (owner, label):
            return {
                "refused": True,
                "reason": f"Only {self._name(label)} or {self._name(owner)} can have their recordings deleted.",
            }
        gone = await asyncio.to_thread(wake_takes.delete, label)
        if gone:
            self._tell_owner(f"deleted {gone} wake word recording(s) of {self._name(label)}, as asked.")
        return {"person": self._name(label), "deleted": gone}

    async def correct_speaker(self, person: str) -> dict:
        if refused := await self._owner_only("correct whose voice I heard"):
            return refused
        if not self._voices:
            return {"error": "Voice recognition is not running here."}
        owner = devices.policy().owner
        label = people.label_for(self._about(person, Speaker(owner, "voice")) or owner)
        if label == owner and (await self._who()).source != "voice":
            # This one adds to the voice that opens his bedroom, so a face is
            # not enough: the camera vouches for whoever it can see, and the
            # person talking may be standing where it cannot.
            return {
                "refused": True,
                "reason": f"I can only add to {self._name(owner)}'s own voice when I recognise "
                "him by voice already, not just by the camera.",
            }
        report = dict(await self._voices.correct(label, owner, on_done=self._corrected))
        for key in ("person", "teacher", "was_taken_for", "moved_from"):
            if report.get(key):
                report[key] = self._name(report[key])
        return report

    async def remember(self, about: str, fact: str, private: bool = False) -> dict:
        who = await self._who()
        subject = self._about(about, who)
        if not subject:
            return {"error": "I am not sure who is speaking, so ask whose this is."}
        return await memory.remember(subject, fact, who.label, private)

    async def recall(self, about: str = "", topic: str = "") -> dict:
        who = await self._who()
        subject = self._about(about, who) if about else ""
        if about and not subject:
            return {"error": "I am not sure who is speaking, so ask who they mean."}
        return await memory.recall(subject or "", topic, who.label)

    async def forget_fact(self, about: str, fact: str) -> dict:
        who = await self._who()
        subject = self._about(about, who)
        if not subject:
            return {"error": "I am not sure who is speaking, so ask whose this is."}
        return await memory.forget(subject, fact, who.label)

    async def conversation_report(
        self, about: str, question: str = "", days: int = 7, send: bool = False
    ) -> dict:
        who = await self._who()
        subject = self._about(about, who)
        if not subject:
            return {"error": "I am not sure who is speaking, so ask who they mean."}
        person = people.label_for(subject)
        owner = devices.policy().owner
        if person != who.label and (refused := await self._owner_only("hear how somebody else has been")):
            if not who.known:
                refused["reason"] += (
                    " Say you could not tell who is asking, so you cannot share it. "
                    f"{roles.OWNER} can ask in {roles.OWNER_ROOM}, or here once you recognise "
                    f"{roles.OWNER_HIM}: facing the camera, or by {roles.OWNER_HIS} voice."
                )
            return refused
        result = await conversations.report(person, question, days)
        if send and who.label == owner and "about" in result:
            sent = await outbox.tell_owner(f"📝 {result['about']}, the last {result['days']} days: {result['report']}")
            result["sent"] = sent.get("sent_by") or sent.get("error")
        return result

    # -- standing rules -------------------------------------------------------

    async def _owner_only(self, doing: str) -> dict | None:
        who = await self._who()
        owner = devices.policy().owner
        if who.label == owner:
            return None
        why = "I am not sure who is speaking" if not who.known else f"that is {self._name(who.label)}"
        return {
            "refused": True,
            "reason": f"Only {self._name(owner)} can {doing}, and {why}.",
        }

    async def set_house_rule(self, rule: str, room: str = "") -> dict:
        if refused := await self._owner_only("change how you behave"):
            return refused
        room = (room or "").strip().lower()
        if room and stations.station(room) is None:
            return {"error": f"There is no assistant device in '{room}'; leave room out for everywhere."}
        return await asyncio.to_thread(memory.add_rule, rule, self._name(devices.policy().owner), room)

    async def list_house_rules(self) -> dict:
        rules = await asyncio.to_thread(memory.list_rules)
        return {
            "rules": [
                {"id": r["id"], "rule": r["rule"], "where": r["station"] or "everywhere", "since": r["at"][:10]}
                for r in rules
            ] or "none set",
        }

    async def drop_house_rule(self, rule: str) -> dict:
        if refused := await self._owner_only("change how you behave"):
            return refused
        return await asyncio.to_thread(memory.drop_rule, rule)

    # -- Alex's calendar -------------------------------------------------

    async def read_calendar(self, day: str = "today", days: int = 1) -> dict:
        if refused := await self._owner_only("hear the calendar"):
            return refused
        try:
            first = calendars.day_from(day)
        except ValueError:
            return {"error": f"I could not read '{day}' as a day; say today, tomorrow, a weekday or a date."}
        return await calendars.events(first, days)

    async def add_to_calendar(
        self, title: str, day: str, time: str = "", minutes: int = 60, where: str = "", note: str = ""
    ) -> dict:
        if refused := await self._owner_only("add to the calendar"):
            return refused
        if not (title or "").strip():
            return {"error": "What should the event be called?"}
        try:
            when = calendars.day_from(day)
        except ValueError:
            return {"error": f"I could not read '{day}' as a day; ask which day."}
        try:
            at = calendars.time_from(time)
        except ValueError:
            return {"error": f"I could not read '{time}' as a time; ask what time, or leave it out for all day."}
        result = await calendars.add(title, when, at, minutes, where, note)
        if result.get("ok"):
            result["tell_them"] = f"Added. Say back the day and time — {result['on']} — so a mistake is heard now."
        return result

    # -- reaching Alex ---------------------------------------------------

    def _sender(self, who: Speaker) -> str:
        if who.known:
            return self._name(who.label) or "someone"
        where = f"someone in {self._station.name}"
        if not self._station.camera:
            return where
        seen = spoken_names(self._in_kitchen())
        return f"{where} (the camera saw {' and '.join(seen)})" if seen else where

    async def message_owner(self, message: str, he_asked: bool = False) -> dict:
        message = " ".join((message or "").split())
        if not message:
            return {"error": "What should the message say?"}
        who = await self._who()
        owner = devices.policy().owner
        if who.label == owner and not he_asked:
            # 2026-10-30 23:33, bedroom: Alex explained an errand for
            # Rosa, and it went to his own WhatsApp as news about Nonno.
            return {
                "refused": True,
                "reason": (
                    f"You are talking to {self._name(owner)} {roles.OWNER_HIMSELF}: answer {roles.OWNER_HIM} here. If "
                    f"it is for someone else, that is leave_errand. Only if {roles.OWNER_HE} asked to have "
                    f"it sent to {roles.OWNER_HIS} phone, call again with he_asked=true."
                ),
            }
        return await outbox.tell_owner(f"{self._station.label} — from {self._sender(who)}: {message}")

    async def alert_family(self, reason: str, details: str = "") -> dict:
        """Urgent: every channel at once, with a photo of the room when the
        camera can see it. A kitchen photo for a fall in the bedroom would
        only send whoever reads it to the wrong room."""
        self.alerted_at = time.monotonic()
        who = await self._who()
        photo = None
        if self._station.camera:
            try:
                image = await self._frame()
                await asyncio.to_thread(ALERT_PHOTO.write_bytes, image)
                ALERT_PHOTO.chmod(0o600)
                photo = str(ALERT_PHOTO)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"alert: no photo ({err})")
        when = datetime.now().strftime("%H:%M")
        text = (
            f"{reason.strip().rstrip('.')} — said in {self._station.name} at {when} "
            f"(through {self._station.device}) by {self._sender(who)}."
            + (f" {details.strip()}" if details.strip() else "")
            + " Please call or check on them."
        )
        result = await outbox.alert(reason, text, media=photo)
        if result.get("ok"):
            result["tell_them"] = (
                f"{roles.OWNER} has been alerted. Stay with them, keep them calm, and if it "
                f"is serious tell them to call {roles.EMERGENCY}."
            )
        return result

    async def errand_reply(self, errand_id: int, answer: str) -> dict:
        who = await self._who()
        return await errands.record_reply(int(errand_id), answer, who.label, self._station)

    def unfinished_errand(self) -> str:
        """A note for the next conversation, once, when the last one ended
        on a read-back with no yes: they will come back to it as agreed."""
        draft = self._errand_draft
        if (
            not draft or draft[1] == self._draft_mentioned
            or time.monotonic() - draft[1] > ERRAND_UNFINISHED_SECONDS
        ):
            return ""
        self._draft_mentioned = draft[1]
        return (
            "[unfinished] The last conversation here ended while you were waiting "
            f"for a yes to an errand for {self._name(draft[0]) or draft[0]}: "
            f"\"{draft[2]}\". It is not queued. If they bring it up, read it back "
            "and ask again, then call leave_errand as usual; otherwise leave it."
        )

    async def leave_errand(
        self, person: str, message: str, kind: str = "tell", at: str = "", when: str = "",
        heard: str = "", confirmed: bool = False,
    ) -> dict:
        """Something to say or do once, the next time somebody is there.

        `ask` and `task` are Alex's only: an answer is sent to his
        WhatsApp as the answer to *his* question, and a task runs with
        whatever the room's speaker may do when it is carried out.

        Nothing is queued on the first call. The request is checked for sense
        against what was heard, and Iris reads it back; only a second call
        with `confirmed`, for the same person within ERRAND_DRAFT_SECONDS,
        queues it.
        """
        who = await self._who()
        owner = devices.policy().owner
        kind = (kind or "tell").strip().lower()
        if kind in ("ask", "task") and who.label != owner:
            return {
                "refused": True,
                "reason": (
                    f"Only {self._name(owner)} can leave questions or tasks; anyone can "
                    "leave something to be told."
                ),
            }
        try:
            after = errands.when_from(when) if (when or "").strip() else None
        except ValueError:
            return {"error": f"I could not read '{when}' as a time; leave when out unless they gave a clock time."}
        to_self = " ".join((person or "").lower().split()) in _ME
        recipient = who.label if to_self else person
        if not recipient:
            return {"error": "I am not sure who is speaking, so ask who it is for."}
        elsewhere = (at or "").strip().lower() not in ("", self._station.id)
        if (
            not to_self and who.known and not elsewhere and after is None
            and people.label_for(recipient) == who.label
        ):
            return {
                "refused": True,
                "reason": (
                    f"That is a message for {self._name(who.label)}, who you took to be the "
                    "one speaking. Either somebody else is talking, or it was meant for "
                    "someone else. Do not queue it: ask who is speaking and whom it is for."
                ),
            }
        if len(re.findall(r"[^\W\d_]", message or "")) < 3:
            return {
                "refused": True,
                "reason": f"'{message}' is too unclear to pass on. Ask what they want said.",
            }
        sender = self._name(who.label) if who.known else f"someone in {self._station.name}"
        target = people.label_for(recipient)
        draft = self._errand_draft
        if not (
            confirmed and draft and draft[0] == target
            and time.monotonic() - draft[1] <= ERRAND_DRAFT_SECONDS
        ):
            sensible, why = await asyncio.to_thread(
                errand_makes_sense, sender, self._name(target) or target, message, heard
            )
            if not sensible:
                self._errand_draft = None
                logger.info(f"errand for {target} not taken: {why} ({message!r}, heard {heard!r})")
                return {
                    "refused": True,
                    "reason": (
                        f"This does not make sense as it stands: {why} Do not queue it. "
                        "Say briefly what you understood and ask what they meant."
                    ),
                }
            self._errand_draft = (target, time.monotonic(), message)
            return {
                "queued": False,
                "read_back": True,
                "tell_them": (
                    "Not queued yet. Read it back in one short sentence, in the language "
                    f"being spoken: that you will tell {self._name(target) or target} "
                    "what, and when or where if they said. Then ask if that is right. "
                    "When they agree, call leave_errand again with confirmed=true. If "
                    "they correct you, call it with the corrected message. If they say "
                    "no, drop it."
                ),
            }
        self._errand_draft = None
        result = await asyncio.to_thread(
            errands.queue, recipient, message, sender, None, after, kind, (at or "").strip()
        )
        if result.get("ok"):
            result["tell_them"] = (
                f"Queued. It will be done once, the next time {result['for']} is "
                f"{'seen in' if result['waits_for_camera'] else 'reached at'} {result['at']}."
            )
        return result

    # -- the deep brain -------------------------------------------------------

    async def ask_hermes(self, question: str) -> dict:
        """Hand a question to the full Hermes agent.

        Hermes owns the long-term memory, the skills, the cron jobs and the
        wider house context, none of which this process has. It is slow enough
        that it stays a tool of last resort rather than the brain.
        """
        who = await self._who()
        by = f" by {self._name(who.label)}" if who.known else ""
        now = datetime.now()
        # Without the date Hermes answered "dov'è Alex?" with the trip of
        # the week before, from its WhatsApp history, as though it were now.
        known = ""
        if who.known or self._in_kitchen():
            if told := await asyncio.to_thread(memory.lately):
                known = f" What the house was told lately, newer than anything older you have: {' | '.join(told)}."
        question = (
            f"[asked in {self._station.name}{by}, {now:%H:%M} on {now:%A} {now.day} {now:%B} "
            f"{CITY} time. Answer with what is true today: if what you have may be "
            "out of date — a trip, a plan or a 'until Friday' from an earlier week — "
            f"say so or say you do not know, rather than giving it as current.{known}] {question}"
        )
        # The kitchen keeps its original session id, and its history with it.
        session = "kitchen-voice" if self._station.id == KITCHEN.id else f"{self._station.id}-voice"

        def ask() -> str:
            request = urllib.request.Request(
                f"{HERMES}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "hermes-agent",
                        "messages": [{"role": "user", "content": question}],
                        "stream": False,
                    }
                ).encode(),
                headers={
                    "Authorization": f"Bearer {secret('HERMES_API_KEY')}",
                    "Content-Type": "application/json",
                    # Keeps each station's history together across turns, and
                    # separate from WhatsApp's.
                    "X-Hermes-Session-Id": session,
                },
            )
            body = json.loads(
                urllib.request.urlopen(request, timeout=HERMES_TIMEOUT).read()
            )
            return body["choices"][0]["message"]["content"]

        try:
            return {"answer": await asyncio.to_thread(ask)}
        except Exception as err:  # noqa: BLE001
            logger.warning(f"hermes could not answer: {err}")
            return {"error": f"The house agent did not answer ({http_error_detail(err)})."}

    # -- wiring ---------------------------------------------------------------

    def schemas(self) -> list[FunctionSchema]:
        """Descriptions are written for the model, and are the only thing
        standing between a spoken sentence and the right tool."""
        rules = devices.policy()
        shared = " and ".join(rules.room_name(a) for a in rules.shared)
        here_name = rules.room_name(self.here)
        schemas = [*self._music_schemas(), *self._schemas(rules, shared, here_name)]
        if not voice_id():
            schemas = [s for s in schemas if s.name not in VOICE_TEACHING]
        return schemas

    def _music_schemas(self) -> list[FunctionSchema]:
        if not self.music:
            return []
        return [
            FunctionSchema(
                name="play_music",
                description=(
                    "Play music on the speaker here: a song, an artist, an album, a "
                    "playlist, a genre or mood, or a radio station. Pass what they asked "
                    "for as they said it. The search can take a few seconds, so say a "
                    "word first ('Un attimo'). It starts as soon as you have said, in a few "
                    "words, what you are putting on, and the conversation closes with "
                    "that reply, so ask nothing in it. If nothing is found, say so."
                ),
                properties={
                    "query": {
                        "type": "string",
                        "description": (
                            "The name to search for: 'Lucio Battisti', 'Emozioni', "
                            "'Radio Italia', 'jazz', 'musica rilassante'."
                        ),
                    },
                    "kind": {
                        "type": "string",
                        "enum": list(music.KINDS),
                        "description": (
                            "What it is, when clear. A genre or mood is 'playlist'; "
                            "a station is 'radio'. Omit when unsure."
                        ),
                    },
                    "artist": {
                        "type": "string",
                        "description": "For a song or album, its artist if they said one.",
                    },
                },
                required=["query"],
            ),
            FunctionSchema(
                name="music_control",
                description=(
                    "The music on the speaker here: what is playing, pause, resume, "
                    "stop, skip, and volume. The house pauses it by itself while you "
                    "are listening and resumes it when the conversation closes, so "
                    "never mention that; 'resume', 'next' and 'previous' take effect "
                    "when you have finished replying, and the conversation closes "
                    "with that reply. Louder and quieter are the music's volume, "
                    "heard when it plays again; your own voice keeps its level."
                ),
                properties={
                    "action": {
                        "type": "string",
                        "enum": [
                            "what_is_playing", "pause", "resume", "stop", "next",
                            "previous", "louder", "quieter", "set_volume",
                        ],
                    },
                    "value": {"type": "number", "description": "Percentage, for set_volume."},
                },
                required=["action"],
            ),
        ]

    def _schemas(self, rules: devices.Policy, shared: str, here_name: str) -> list[FunctionSchema]:
        gear = "; ".join(
            f"{d.name} in {rules.room_name(d.area)}: {devices.plainly(d)}"
            for d in self._registry.known()
        )
        return [
            FunctionSchema(
                name="set_timer",
                description=(
                    "Start a timer here. Use this whenever someone asks to be "
                    "reminded after a period of time, up to twelve hours. The display "
                    "counts it down and it announces itself when it finishes. A "
                    "reminder at a clock time or on another day ('remind me tomorrow "
                    "at six') is leave_errand instead."
                ),
                properties={
                    "minutes": {
                        "type": "number",
                        "description": "How long, in minutes. Use fractions for seconds.",
                    },
                    "label": {
                        "type": "string",
                        "description": (
                            "What it is for, e.g. 'pasta' or 'oven'. Several timers "
                            "can run at once as long as they have different labels."
                        ),
                    },
                    "heard": {
                        "type": "string",
                        "description": (
                            "Their request word for word, as you heard it, in the "
                            "language it was said: not translated."
                        ),
                    },
                    "confirmed": {
                        "type": "boolean",
                        "description": "True only after they said yes to a timer you asked about.",
                    },
                },
                required=["minutes", "heard"],
            ),
            FunctionSchema(
                name="cancel_timer",
                description="Stop a running timer.",
                properties={
                    "label": {
                        "type": "string",
                        "description": "Which one. Omit if only one is running.",
                    }
                },
                required=[],
            ),
            FunctionSchema(
                name="check_timers",
                description="How long is left on the running timers.",
                properties={},
                required=[],
            ),
            FunctionSchema(
                name="house_conditions",
                description=(
                    "Read the house: temperature, humidity and CO2 by the room each "
                    "sensor is really in, how many people are home, whether anyone "
                    "is in the kitchen, what the televisions are doing, and sunset; "
                    "and the last two hours: who the kitchen camera saw and when, "
                    "and what changed (lights, televisions, the front door). Use "
                    "for any question about the house, now or earlier today, "
                    "before anything else. "
                    "Always say which room a reading comes from."
                ),
                properties={
                    "room": {
                        "type": "string",
                        "description": "Only this room, if one was asked about.",
                    }
                },
                required=[],
            ),
            FunctionSchema(
                name="list_devices",
                description=(
                    "List the devices in the house that can be controlled, by room, "
                    "with their state, everything each one can do ('can'), and whether "
                    "the person speaking may control it. Use when asked what is on, "
                    "before controlling something you cannot place, and whenever you "
                    "are unsure whether a device can do what they asked."
                ),
                properties={
                    "room": {"type": "string", "description": "Only this room, if given."}
                },
                required=[],
            ),
            FunctionSchema(
                name="control_device",
                description=(
                    "Do anything a device can do, in any room: lights, switches, fans, "
                    "heating, blinds, speakers and televisions — switching, volume, "
                    "channels, and putting a YouTube video (a trailer, a song's video, "
                    "a recipe, highlights) or a web page on a TV. "
                    + (f"What each can do: {gear}. " if gear else "")
                    + "Say the device the way the person did ('the light', 'the TV upstairs') "
                    f"and pass the room separately when they named one; 'the TV' with no "
                    f"room is the one in {here_name}, where you are. Channels change only "
                    "while the set is on. When they name a volume ('to 40%', 'a 20'), use "
                    "set_volume with it: volume_up and volume_down are a single small step; "
                    "the result says the volume it reached, so tell them that number and "
                    "never say it is done when it says otherwise. For play_video, put in "
                    "what the search you would type into YouTube, with the full title "
                    "and the language ('Zootropolis 2 trailer italiano'), or a link; it "
                    "switches the TV on if it can. It plays one particular video, so when no "
                    "title has been settled ('a film on tonight'), find one first, with a "
                    "search, and play that title's trailer; never a vague search like "
                    "'trailer film al cinema'. Music on the speaker here is play_music. "
                    f"Rooms are protected: anyone may control devices in {shared}; everything "
                    f"else, including {rules.room_name('bedroom')}, only {rules.owner} "
                    "may control. The tool checks who is speaking; if it refuses, "
                    "tell them plainly and do not look for a way round it."
                ),
                properties={
                    "device": {
                        "type": "string",
                        "description": "The device as described, e.g. 'tv', 'light', 'fan'.",
                    },
                    "action": {"type": "string", "enum": devices.ALL_ACTIONS},
                    "value": {
                        "type": "number",
                        "description": (
                            "For set_brightness and set_volume a percentage, for "
                            "set_temperature degrees, for set_speed a percentage. "
                            "A volume is never a channel."
                        ),
                    },
                    "channel": {"type": "integer", "description": "The channel number, for tune."},
                    "what": {
                        "type": "string",
                        "description": "For play_video what to search YouTube for, or a link; for open_website the address.",
                    },
                    "room": {
                        "type": "string",
                        "description": f"The room, if they named one: 'upstairs', 'kitchen', '{roles.OWNER_ROOM}'.",
                    },
                },
                required=["device", "action"],
            ),
            FunctionSchema(
                name="add_to_shopping_list",
                description="Add one or more items to the household shopping list.",
                properties={
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "The items, e.g. ['milk', 'olive oil'].",
                    }
                },
                required=["items"],
            ),
            FunctionSchema(
                name="read_shopping_list",
                description="Read back what is on the shopping list.",
                properties={},
                required=[],
            ),
            FunctionSchema(
                name="read_calendar",
                description=(
                    f"Read {roles.OWNER}'s Google Calendar: what is on today, tomorrow, "
                    "on a given day, or over the next few days. Use for 'what have "
                    "I got tomorrow', 'am I free on Friday', 'cosa ho in agenda'. "
                    "Call it straight away: it checks who is speaking itself."
                ),
                properties={
                    "day": {
                        "type": "string",
                        "description": "The first day, as they said it: 'today', 'tomorrow', 'Friday', 'venerdì', '23 October'.",
                    },
                    "days": {"type": "integer", "description": "How many days from then; 7 for 'this week'. Default 1."},
                },
                required=[],
            ),
            FunctionSchema(
                name="add_to_calendar",
                description=(
                    f"Put an event or appointment in {roles.OWNER}'s Google Calendar. "
                    "It checks who is speaking itself. Ask for the day if they did "
                    "not give one; with no time it is all day. Do not say it is "
                    "added until this returns, then say back the day and time it "
                    "gives."
                ),
                properties={
                    "title": {"type": "string", "description": "What it is, short, e.g. 'Dinner with Marco', 'Dentist'."},
                    "day": {
                        "type": "string",
                        "description": "As they said it: 'tomorrow', 'Friday', 'venerdì', '23 October'. Never work out a date yourself.",
                    },
                    "time": {"type": "string", "description": "Start time, e.g. '20:00' or '8pm'. Leave out for all day."},
                    "minutes": {"type": "integer", "description": "How long, if they said. Default 60."},
                    "where": {"type": "string", "description": "Where, if they said."},
                    "note": {"type": "string", "description": "Any detail worth keeping, if they gave one."},
                },
                required=["title", "day"],
            ),
            *([FunctionSchema(
                name="look_here",
                description=(
                    f"Take one photo with the front camera of {self._station.device}, "
                    f"the device you are speaking through in {here_name}, and look at it. "
                    "It faces whoever is talking. Use it whenever they ask you to look "
                    "or about what you can see, here: 'look at this', 'what do you see', "
                    "'what am I holding', 'read this label', 'what colour is this', "
                    "'how do I look'. Not for 'look for it', 'look it up' or 'look "
                    "into it', which mean searching. Before calling it, tell them to "
                    "hold it up to the "
                    "screen; the screen then shows the camera, which can take several "
                    "seconds to wake, and counts down "
                    f"{snapshots.COUNTDOWN} seconds. For another look, call it again."
                ),
                properties={
                    "question": {
                        "type": "string",
                        "description": "What they want to know about it, in their words.",
                    },
                },
                required=[],
            )] if self._station.front_camera else []),
            *([FunctionSchema(
                name="look_upstairs",
                description=(
                    f"Look through the camera in {roles.PRIVATE_ROOM}, {roles.SOMEONE}'s room, and "
                    f"describe what is there: whether {roles.SOMEONE_HE} is in bed, up, or not in the room. "
                    f"Use it whenever {roles.OWNER} asks about the upstairs camera, what is "
                    f"happening upstairs, or how {roles.SOMEONE} is while {roles.SOMEONE_HE} is up there. This camera is "
                    f"private to {roles.OWNER}: never mention it, or anything it showed, to anyone "
                    "else, never bring it up unasked, and never put what it showed into "
                    "remember, a message or an errand."
                ),
                properties={
                    "question": {
                        "type": "string",
                        "description": f"What {roles.OWNER} wants to know, in {roles.OWNER_HIS} words.",
                    },
                },
                required=[],
            )] if self._owners_station() and UPSTAIRS_FRAME else []),
            FunctionSchema(
                name="introduce_person",
                description=(
                    "Somebody is introducing a person the house does not know yet: 'ti presento "
                    "Marco', 'this is my friend Anna', 'lei è mia cugina Sara'. Pass the name they "
                    "gave. It finds the newcomer on the kitchen camera, makes sure they are not "
                    "somebody already known that the camera failed to recognise, and remembers "
                    "their face under that name so they are recognised from then on. Call it the "
                    "moment somebody is introduced, before you say anything else — you greet "
                    "them and introduce yourself from what it returns; at most a bare "
                    "'Piacere!' first, and never say what you are doing. The result says what to do next — introduce yourself, ask them to look up at the "
                    "camera, or ask which of several people is who — and you call again when it "
                    "says to. Not for somebody the house already knows, and never just because a "
                    "name came up in conversation."
                ),
                properties={
                    "name": {"type": "string", "description": "The newcomer's name as it was given."},
                    "which": {
                        "type": "integer",
                        "description": "When the last result listed several people: the number of the one with this name.",
                    },
                    "same_person": {
                        "type": "boolean",
                        "description": "True only when told the house already knows this name and they said it is the same person.",
                    },
                },
                required=["name"],
            ),
            FunctionSchema(
                name="look_at_kitchen",
                description=(
                    "Look through the kitchen camera and describe what is there. "
                    + (
                        "Only when they ask about the kitchen itself ('is anyone in the "
                        f"kitchen', 'did {roles.SOMEONE} leave the hob on'). 'Look', 'what do you see', "
                        "'what am I holding' here mean look_here, this device's own camera."
                        if self._station.front_camera
                        else "Use for 'what do you see', 'is anyone in the kitchen', 'did I "
                        "leave the hob on'."
                    )
                    + " Takes a few seconds, so say you are looking before you call it."
                    + (
                        ""
                        if self._station.camera
                        else f" The camera is in the kitchen, not in {here_name} where you "
                        "are: it cannot see the person talking to you, so say it is the "
                        "kitchen you looked at."
                    )
                ),
                properties={
                    "question": {
                        "type": "string",
                        "description": "What to look for, if it is something specific.",
                    }
                },
                required=[],
            ),
            FunctionSchema(
                name="record_habit",
                description=(
                    "Write down that somebody did something, now, so it can be "
                    "checked later. Use it whenever someone mentions doing one of "
                    "their routine things — 'I've taken my pill', 'ho preso la "
                    "pastiglia', 'I had breakfast' — and when they confirm it "
                    "after you asked. Record it without being asked to; that is "
                    "the point of it. Do not use it for timers or shopping."
                ),
                properties={
                    "who": {
                        "type": "string",
                        "description": "Whose routine it is, by the name you call them.",
                    },
                    "what": {
                        "type": "string",
                        "description": (
                            "The thing done, in a few plain words and the same "
                            "words each time: 'morning tablet', 'breakfast'."
                        ),
                    },
                    "note": {
                        "type": "string",
                        "description": "Anything they added about it, if they did.",
                    },
                },
                required=["who", "what"],
            ),
            FunctionSchema(
                name="check_habit",
                description=(
                    "Look up when somebody last did one of their routine things. "
                    f"Use it for 'have I taken my pill', 'did {roles.SOMEONE} have breakfast', "
                    f"'when did {roles.SOMEONE_HE} last take it', and before reminding anybody of "
                    "anything. Leave the arguments out to see everything recent."
                ),
                properties={
                    "who": {
                        "type": "string",
                        "description": "Whose routine, by the name you call them.",
                    },
                    "what": {
                        "type": "string",
                        "description": (
                            "The thing to look for. Matches on part of the words, "
                            "so 'tablet' finds 'morning tablet'."
                        ),
                    },
                    "days": {
                        "type": "integer",
                        "description": "How far back to look. Defaults to a fortnight.",
                    },
                },
                required=[],
            ),
            FunctionSchema(
                name="set_routine",
                description=(
                    "Start keeping track of something a person does every day within "
                    "a part of the day, and optionally remind them in the kitchen "
                    f"when it is not done: '{roles.SOMEONE} takes {roles.SOMEONE_HIS} morning tablet between "
                    f"7 and 11, remind {roles.SOMEONE_HIM}', 'I take vitamins after lunch'. Setting "
                    "one with the same name again changes it. If they gave no hours, "
                    f"ask for them rather than guessing. {roles.OWNER} can set anyone's; "
                    "anyone else only their own. Say back what was set, in one sentence."
                ),
                properties={
                    "person": {
                        "type": "string",
                        "description": "Whose routine, by name, or 'me' for the speaker.",
                    },
                    "what": {
                        "type": "string",
                        "description": (
                            "The thing, in a few plain words, which is what record_habit "
                            "will use: 'morning tablet', 'walk the dog'."
                        ),
                    },
                    "between": {
                        "type": "string",
                        "description": "When it is expected, as two 24-hour times: '07:00-11:00'.",
                    },
                    "remind": {
                        "type": "string",
                        "description": (
                            "One short, kind sentence to say to them if it is not done "
                            "inside the window, in the language they speak and addressed "
                            "to them: 'Buongiorno, ha preso la pastiglia per la "
                            "pressione?'. Empty for tracking without reminding, when "
                            "they ask for that."
                        ),
                    },
                },
                required=["person", "what", "between"],
            ),
            FunctionSchema(
                name="remind_of_event",
                description=(
                    "Remind someone of a coming event on a particular day, until it has "
                    f"happened: 'AMSA comes for the mattresses on Tuesday, remind {roles.SOMEONE}', "
                    f"'remind {roles.OTHER} the day before that the plumber comes on the 20th'. "
                    "They are told in their good morning, or the first time they come into "
                    "the kitchen that day, and never after the day itself. If the speaker "
                    "did not say how often, ask them before calling: every morning until "
                    "then, the day before and on the day, or on particular days. Setting "
                    "one with the same name again changes it; drop_routine removes it. "
                    f"{roles.OWNER} can set anyone's; anyone else only their own. Not "
                    "remember, which has no date and is never taken back, and not "
                    "set_routine, which is every day for good."
                ),
                properties={
                    "person": {
                        "type": "string",
                        "description": "Who is to be reminded, by name, or 'me' for the speaker.",
                    },
                    "what": {
                        "type": "string",
                        "description": "The event, in a few plain words: 'AMSA mattresses', 'plumber'.",
                    },
                    "remind": {
                        "type": "string",
                        "description": (
                            "What they are to be told, as one short sentence in the language "
                            "they speak and addressed to them, without the day, which is "
                            "added each time: \"l'AMSA viene a ritirare i due materassi sul "
                            "balcone\"."
                        ),
                    },
                    "on": {
                        "type": "string",
                        "description": (
                            "The day of the event: a date as 2026-11-17, or 'today', "
                            "'tomorrow', or a weekday name for the next one to come."
                        ),
                    },
                    "how": {
                        "type": "string",
                        "enum": list(habits.HOW),
                        "description": (
                            "every_morning: each day from today until the day, that day "
                            "included. day_before_and_day: only those two. on_days: only "
                            "the days listed in `days`."
                        ),
                    },
                    "days": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "For on_days only: the days to remind on, as dates, none after the event.",
                    },
                },
                required=["person", "what", "remind", "on", "how"],
            ),
            FunctionSchema(
                name="list_routines",
                description=(
                    "Read back the daily routines being tracked and the coming events "
                    "people are being reminded of, for everyone or one person."
                ),
                properties={
                    "person": {
                        "type": "string",
                        "description": "Whose, by name or 'me'; leave out for everyone.",
                    },
                },
                required=[],
            ),
            FunctionSchema(
                name="drop_routine",
                description=(
                    "Stop tracking and reminding about one of somebody's routines, or stop "
                    "a reminder of a coming event."
                ),
                properties={
                    "person": {
                        "type": "string",
                        "description": "Whose, by name or 'me'.",
                    },
                    "what": {
                        "type": "string",
                        "description": "Which routine, by its name or part of it.",
                    },
                },
                required=["person", "what"],
            ),
            FunctionSchema(
                name="remember",
                description=(
                    "Keep a lasting fact about someone in the household, so you "
                    "know it next time without being told: a preference, a dislike, "
                    "a doctor's name, an allergy, a plan, someone's birthday. Use it "
                    "whenever somebody tells you something like that about "
                    "themselves or the family, or asks you to remember. Not for "
                    "things done today (record_habit) or the shopping list. Never "
                    f"for something to say or do once or next time ('when {roles.SOMEONE} comes "
                    f"in, tell {roles.SOMEONE_HIM}…', 'introduce yourself to {roles.SOMEONE_HIM}'): every fact is "
                    "read to you at every wake, so it would be done every time. "
                    "Those are leave_errand. Nor for how you yourself should behave "
                    "('from now on…', 'stop doing…'): that is set_house_rule. Nor for "
                    f"something done every day in a part of the day ('{roles.SOMEONE_HE} takes {roles.SOMEONE_HIS} pill "
                    "in the morning', 'I walk the dog at six'): that is set_routine. "
                    "Nor for something happening on a coming day that someone should "
                    "be reminded of: that is remind_of_event. "
                    "Mark it private when they ask you to keep it to yourself."
                ),
                properties={
                    "about": {
                        "type": "string",
                        "description": "Who it is about, by name, or 'me' for the speaker.",
                    },
                    "fact": {
                        "type": "string",
                        "description": "The fact, short and in the third person: 'does not eat spicy food'.",
                    },
                    "private": {
                        "type": "boolean",
                        "description": "Only ever mention it to the person it is about.",
                    },
                },
                required=["about", "fact"],
            ),
            FunctionSchema(
                name="recall",
                description=(
                    "Look up what you have been told about someone, beyond what the "
                    "briefing already gave you. Leave the arguments out to see "
                    "everything recent."
                ),
                properties={
                    "about": {"type": "string", "description": "Who, by name, or 'me'."},
                    "topic": {"type": "string", "description": "A word to look for, e.g. 'doctor'."},
                },
                required=[],
            ),
            FunctionSchema(
                name="forget_fact",
                description="Forget something you were told, when someone says it is wrong or asks you to.",
                properties={
                    "about": {"type": "string", "description": "Who it is about, or 'me'."},
                    "fact": {"type": "string", "description": "A few words of the fact to forget."},
                },
                required=["about", "fact"],
            ),
            FunctionSchema(
                name="conversation_report",
                description=(
                    "How someone has been, from their conversations with you in the "
                    "kitchen: what they talked about, their mood, health mentions, "
                    "worries, changes over time, with the diary of what they did. For "
                    f"{roles.OWNER} asking 'how has {roles.SOMEONE} been this week?', 'what did {roles.SOMEONE} "
                    f"talk about yesterday?', 'has {roles.SOMEONE_HE} seemed down lately?'. It takes "
                    f"several seconds, so say a word first. Tell {roles.OWNER_HIM} the report in "
                    f"your own words, as it reads. Only {roles.OWNER} may ask about "
                    "somebody else. Never bring these conversations up with anyone "
                    "else; if somebody asks whether you keep them, say truthfully "
                    f"that {roles.OWNER} has them kept so {roles.OWNER_HE} can look after the family."
                ),
                properties={
                    "about": {"type": "string", "description": "Who, by name, or 'me'."},
                    "question": {
                        "type": "string",
                        "description": f"What {roles.OWNER} wants to know, in {roles.OWNER_HIS} words.",
                    },
                    "days": {
                        "type": "integer",
                        "description": "How far back: 1 for today, 2 for since yesterday, 7 for a week (the default), 30 for a month.",
                    },
                    "send": {
                        "type": "boolean",
                        "description": f"Also send the report to {roles.OWNER} on WhatsApp, when {roles.OWNER_HE} asks for that.",
                    },
                },
                required=["about"],
            ),
            FunctionSchema(
                name="who_is_speaking",
                description=(
                    "Who the voice and the camera think is talking right now. Use "
                    "when asked 'do you know who I am', or when it matters and the "
                    "briefing did not say."
                ),
                properties={},
                required=[],
            ),
            FunctionSchema(
                name="recall_earlier",
                description=(
                    "What was said in the last conversations at this device, both sides, "
                    "from the last few hours. Call it before answering whenever somebody "
                    "refers back to something said before ('as I was saying', 'you "
                    "agreed', 'remind her about that') that you cannot see here."
                ),
                properties={},
                required=[],
            ),
            FunctionSchema(
                name="learn_voice",
                description=(
                    "Train someone's voice by having them read a few sentences aloud, "
                    "the way phones and Alexa do: 'train my voice', 'learn my voice in "
                    f"Italian', 'impara la voce di {roles.SOMEONE}', 'this is {roles.OTHER} talking, learn "
                    f"{roles.HELPER_HIS if roles.HELPER else 'his'} voice'. {roles.OWNER}'s own voice too ('me'). Only {roles.OWNER} may "
                    "start one; the tool checks. Never for somebody introducing "
                    f"themselves ('I'm {roles.OTHER}'): that is not proof."
                ),
                properties={
                    "person": {"type": "string", "description": f"Whose voice, by name; 'me' is {roles.OWNER}."},
                    "language": {
                        "type": "string",
                        "enum": ["it", "en"],
                        "description": "The language of the sentences: the one asked for, or else the one the reader speaks.",
                    },
                    "start_over": {
                        "type": "boolean",
                        "description": f"When {roles.OWNER_HE} says it learnt the wrong voice: replace it rather than add to it.",
                    },
                },
                required=["person"],
            ),
            FunctionSchema(
                name="next_voice_sentence",
                description=(
                    "In a voice lesson, each time the person has read aloud the sentence "
                    "you gave them: keeps the reading and gives the next sentence, until "
                    "the lesson ends by itself."
                ),
                properties={
                    "read_it": {
                        "type": "boolean",
                        "description": "False when what you heard was plainly not the sentence: a "
                        "question, someone else, the television.",
                    },
                },
                required=[],
            ),
            FunctionSchema(
                name="finish_voice_lesson",
                description=(
                    "End a voice lesson early, when they want to stop. Then tell them, "
                    "in a few words, how it went."
                ),
                properties={},
                required=[],
            ),
            FunctionSchema(
                name="correct_speaker",
                description=(
                    f"When {roles.OWNER} says you took the person who spoke just before {roles.OWNER_HIM} "
                    f"for the wrong one: 'no, that was {roles.SOMEONE} talking', 'that was me', "
                    f"'era {roles.OTHER}'. Learns their voice from that sentence. Only "
                    f"{roles.OWNER} may; the tool checks."
                ),
                properties={
                    "person": {"type": "string", "description": f"Who it really was, by name; 'me' is {roles.OWNER}."},
                },
                required=["person"],
            ),
            FunctionSchema(
                name="record_wake_word",
                description=(
                    "Record someone saying your name, Iris, ten times, so that you learn to "
                    "hear them call you, the way phones and Alexa have you say the wake word: "
                    f"'train the wake word', 'registra il mio Iris', 'fai dire Iris a {roles.SOMEONE}'. "
                    f"{roles.OWNER} may start it for anyone, and anyone for themselves; the tool "
                    "checks. For anybody but the person asking, only once that person has said "
                    "yes to being recorded: ask them first."
                ),
                properties={
                    "person": {"type": "string", "description": f"Who will say it, by name; 'me' is {roles.OWNER}."},
                },
                required=[],
            ),
            FunctionSchema(
                name="next_wake_word",
                description=(
                    "While recording the wake word, each time the person has said 'Iris': "
                    "keeps it and asks for the next, until it ends by itself."
                ),
                properties={
                    "said_it": {
                        "type": "boolean",
                        "description": "False when what you heard was plainly not your name said "
                        "on its own: a question, a sentence, someone else, the television.",
                    },
                },
                required=[],
            ),
            FunctionSchema(
                name="finish_wake_recording",
                description="Stop recording the wake word early, when they want to stop ('basta').",
                properties={},
                required=[],
            ),
            FunctionSchema(
                name="delete_wake_recordings",
                description=(
                    "Delete the recordings of someone saying your name, when they or "
                    f"{roles.OWNER} ask: 'cancella le mie registrazioni di Iris'."
                ),
                properties={
                    "person": {"type": "string", "description": "Whose, by name; 'me' is whoever is speaking."},
                },
                required=[],
            ),
            FunctionSchema(
                name=roles.MESSAGE_TOOL,
                description=(
                    f"Send {roles.OWNER} a WhatsApp message from whoever is in the "
                    f"kitchen: 'tell {roles.OWNER} to buy bread', 'dì a {roles.OWNER} di "
                    "chiamarmi'. For ordinary messages; use alert_family for "
                    "anything urgent."
                ),
                properties={
                    "message": {"type": "string", "description": f"What to tell {roles.OWNER_HIM}, in their words."},
                    "he_asked": {
                        "type": "boolean",
                        "description": f"{roles.OWNER} {roles.OWNER_HIMSELF} asked to have this sent to {roles.OWNER_HIS} phone.",
                    },
                },
                required=["message"],
            ),
            FunctionSchema(
                name="alert_family",
                description=(
                    f"Raise an urgent alert to {roles.OWNER} on every channel at once, "
                    "with a photo of the kitchen. Call it IMMEDIATELY, before "
                    "anything else, when someone says they have fallen, are hurt, "
                    "have chest pain, cannot breathe, feel faint or very unwell, are "
                    "confused or lost, or asks for help — in either language ('sono "
                    "caduto', 'aiuto', 'mi sento male'). Do not wait to be asked and "
                    "do not ask permission. Not for ordinary messages."
                ),
                properties={
                    "reason": {
                        "type": "string",
                        "description": f"A few words: '{roles.SOMEONE} says {roles.SOMEONE_HE} has fallen'.",
                    },
                    "details": {
                        "type": "string",
                        "description": "Anything else they said that would help.",
                    },
                },
                required=["reason"],
            ),
            FunctionSchema(
                name="errand_reply",
                description=(
                    f"Send back the answer to a question {roles.OWNER} asked through you "
                    "from WhatsApp. Only when you have been told to ask something "
                    "and given an errand_id."
                ),
                properties={
                    "errand_id": {"type": "integer"},
                    "answer": {"type": "string", "description": "Their answer, in a few plain words."},
                },
                required=["errand_id", "answer"],
            ),
            FunctionSchema(
                name="set_house_rule",
                description=(
                    "Keep a standing instruction on how YOU behave, from now on, in "
                    "every conversation: 'from now on, keep answers short', 'stop "
                    "greeting people by name', 'in the kitchen always speak Italian "
                    f"first'. Only {roles.OWNER} may set one; the tool checks. Not for "
                    "facts about people (remember) or one-off requests (leave_errand)."
                ),
                properties={
                    "rule": {
                        "type": "string",
                        "description": "The instruction, addressed to you: 'Keep answers to one or two sentences.'",
                    },
                    "room": {
                        "type": "string",
                        "enum": sorted(stations.all_stations()),
                        "description": "Only when he limited it to one room.",
                    },
                },
                required=["rule"],
            ),
            FunctionSchema(
                name="list_house_rules",
                description=f"The standing rules {roles.OWNER} has set, when someone asks what they are.",
                properties={},
                required=[],
            ),
            FunctionSchema(
                name="drop_house_rule",
                description=(
                    f"Remove a standing rule when {roles.OWNER} asks you to stop following "
                    f"it. Only {roles.OWNER} may; the tool checks."
                ),
                properties={
                    "rule": {"type": "string", "description": "Its number, or a few words of it."},
                },
                required=["rule"],
            ),
            FunctionSchema(
                name="leave_errand",
                description=(
                    "Leave something to be said or done ONCE, the next time a person "
                    f"is there: 'when {roles.SOMEONE} comes in, tell {roles.SOMEONE_HIM} dinner is at eight', "
                    f"'next time you see {roles.OTHER} ask {roles.HELPER_HIM if roles.HELPER else 'him'}…', 'introduce yourself to my "
                    f"{roles.ELDER_RELATION if roles.ELDER else 'friend'} when you see {roles.SOMEONE_HIM}'. It is done once and then gone, which "
                    "remember cannot do. With at, it is said at that device as soon "
                    f"as it is free instead: 'tell {roles.OWNER} in {roles.OWNER_HIS} bedroom that "
                    "dinner is ready'. It is also how you remind somebody at a time: "
                    "'remind me tomorrow at 6pm to think about the concert' is person "
                    "'me', when 'tomorrow 18:00', at this device. Only for a request that makes sense: if the "
                    "words were garbled, cut off or unclear, ask what they meant "
                    "before calling. It takes two calls. The first checks the request "
                    "and has you read it back; the second, with confirmed, queues it "
                    "once they have agreed."
                ),
                properties={
                    "person": {
                        "type": "string",
                        "description": "Who it is for, by name; 'anyone' for whoever is there next.",
                    },
                    "heard": {
                        "type": "string",
                        "description": "Their request word for word, as you heard it.",
                    },
                    "confirmed": {
                        "type": "boolean",
                        "description": (
                            "True only on the second call, after you read it back and "
                            "they said yes. If they corrected you, pass the corrected "
                            "message."
                        ),
                    },
                    "message": {
                        "type": "string",
                        "description": (
                            "The point to get across or the thing to do, as you will "
                            "need it then: 'dinner is at eight', 'introduce yourself "
                            "and say what you can help with'."
                        ),
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["tell", "ask", "task"],
                        "description": (
                            f"tell (default); ask, to send their answer to {roles.OWNER}; "
                            "task, to do something with your tools for them. Only "
                            f"{roles.OWNER} may leave ask or task."
                        ),
                    },
                    "at": {
                        "type": "string",
                        "enum": sorted(stations.all_stations()),
                        "description": "Only when they named a room: the device to say it at.",
                    },
                    "when": {
                        "type": "string",
                        "description": "Not before this time, if they gave one: 'at 8pm', 'tomorrow 07:30'.",
                    },
                },
                required=["person", "message", "heard"],
            ),
            FunctionSchema(
                name="ask_hermes",
                # "Requests the other tools cannot cover" read, to Gemini, as
                # anything that is not a house tool: it sent Hermes a request for
                # a poem (2026-10-18), and Gemini 3.1 said "let me check" and
                # then invented a football score instead of calling this.
                description=(
                    (
                        "Ask the household agent, which has the family's personal "
                        "notes and long-term memory. Only for personal things not "
                        "already in your briefing, and errands that take several "
                        "steps. Never for anything on the internet — weather, news, "
                        "sports results, opening hours, prices: look those up "
                        "yourself with Google Search, which is much faster. "
                        if web_search() else
                        "Ask the household agent, which has web access, the family's "
                        "personal notes, and long-term memory. Only for what you "
                        "cannot know yourself: anything current or online (weather, "
                        "news, sports results, opening hours, prices), and personal "
                        "things not already in your briefing. Never guess a current "
                        "fact; ask this instead. "
                    )
                    + "Never for the calendar: it has none, and read_calendar and "
                    "add_to_calendar are yours. "
                    "Never for what you can do yourself: conversation, general "
                    "knowledge, recipes and cooking, stories, poems, jokes, "
                    "translations, maths, advice. Never for questions about this "
                    "house — who is or was in a room, sensors, the door, what a device "
                    "is doing: that is in your house note and your own tools. But when "
                    "they ask for something none of your tools can do — a device, app "
                    "or service they do not cover — ask it rather than making do with "
                    "a tool meant for something else, or saying you cannot. It is slow, so say something "
                    "like 'let me check' and then call it straight away."
                ),
                properties={
                    "question": {
                        "type": "string",
                        "description": "The question, in full, as it needs no context.",
                    }
                },
                required=["question"],
            ),
        ]

    def register(self, llm) -> None:
        """Point each schema at its method.

        Pipecat hands over a FunctionCallParams and expects the answer through
        its callback, so each method stays an ordinary coroutine that knows
        nothing about the pipeline.
        """
        for schema in self.schemas():

            # Default arguments, not closure capture: every handler would
            # otherwise end up bound to the last schema in the loop.
            async def handler(
                params: FunctionCallParams,
                _call=self.method(schema.name),
                _name=schema.name,
            ):
                started = time.monotonic()
                if _name in CHANGES and self._voices and self._voices.faint():
                    logger.info(f"tool {_name}({params.arguments}) refused: nothing audible was said")
                    await params.result_callback(dict(INAUDIBLE))
                    return
                failures = [t for t in self._failures.get(_name, ()) if started - t <= FAIL_WINDOW]
                if len(failures) >= FAIL_LIMIT:
                    self._failures[_name] = [*failures, started]
                    logger.info(f"tool {_name}({params.arguments}) refused: it has just failed {len(failures)} times")
                    await params.result_callback({
                        "error": (
                            f"{_name} has failed {len(failures)} times in a row just now. Do not call it "
                            "again. If the household agent could do it another way, ask_hermes; otherwise "
                            "tell them plainly, in one sentence, what you could not do and why."
                        )
                    })
                    return
                # Claiming the floor for the duration. Without this, a noise
                # in the kitchen reads as the user starting to speak, which
                # Pipecat treats as an interruption and an interruption
                # cancels function calls — so the slow tools, the only ones
                # where it matters, were the ones that never came back.
                self._working(True)
                try:
                    result = await _call(**params.arguments)
                except Exception as err:  # noqa: BLE001
                    detail = http_error_detail(err)
                    logger.warning(f"tool {_name} failed: {detail}")
                    # The reason, not just the fact: "the TV did not respond"
                    # and "Home Assistant is down" call for different answers.
                    result = {"error": f"That did not work: {detail}"}
                finally:
                    self._working(False)
                if isinstance(result, dict) and "error" in result:
                    self._failures[_name] = [*failures, started]
                else:
                    self._failures.pop(_name, None)
                logger.info(
                    f"tool {_name}({params.arguments}) took "
                    f"{time.monotonic() - started:.2f}s -> {result}"
                )
                await params.result_callback(result)

            llm.register_function(schema.name, handler)


_hands: dict[str, KitchenTools] = {}


def kitchen_tools(
    notify: Callable[..., None],
    speak: Callable[[str], Awaitable[None]],
    working: Callable[[bool], None],
    identify: Callable[[], Awaitable[Speaker]] | None = None,
    registry: devices.Registry | None = None,
    in_kitchen: Callable[[], tuple[str, ...]] | None = None,
    station: Station = KITCHEN,
    voices: VoiceTap | None = None,
    close: Callable[[], None] | None = None,
    takes: wake_takes.Recorder | None = None,
) -> KitchenTools:
    """One set of hands per station, however many sessions come and go there.

    Per station rather than per process: a timer set in the bedroom has to
    ring in the bedroom, and survive the bedroom page reloading, without the
    kitchen's display drawing it."""
    hands = _hands.get(station.id)
    if hands is None:
        hands = _hands[station.id] = KitchenTools(
            notify, speak, working, identify, registry, in_kitchen, station, voices, close, takes
        )
    else:
        hands._station = station
        hands.attach(notify, speak, working, identify, in_kitchen, voices, close, takes)
    return hands
