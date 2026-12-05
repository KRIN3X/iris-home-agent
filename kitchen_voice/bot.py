#!/usr/bin/env python3
"""Kitchen voice agent — speech-to-speech, replacing the chained Assist path.

The Echo Show's browser holds the microphone and the speaker, connects here over
WebRTC, and this process relays to a realtime model. That removes every link the
old design needed in between: scrcpy, ADB, ffmpeg, Whisper, the Assist sheet,
and a separate TTS.

    Echo Show browser (mic + speaker + AEC, via WebRTC)
      -> SmallWebRTCTransport
      -> realtime model (speech in, speech out, one round trip)
      -> tools executed here, against Home Assistant on localhost

MODEL is the only thing to change to move between providers — the word in the
`voice_model` file, or KITCHEN_VOICE_MODEL — and both speak the same Pipecat
interface, which is the reason for running a harness at all.

Secrets come from ~/.ka_secrets and are never logged.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import time
import unicodedata
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger

from collections import deque
from collections.abc import Awaitable, Callable

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info
from wyoming.wake import Detect, Detection

from pipecat.audio.resamplers.soxr_stream_resampler import SOXRStreamAudioResampler
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMUpdateSettingsFrame,
    OutputAudioRawFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    TranscriptionFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frameworks.rtvi.observer import (
    RTVIFunctionCallReportLevel,
    RTVIObserverParams,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import TransportParams

import blank_audio
import config
import conversations
import cues
import devices
from distress import DistressNet
import memory
import music
import outbox
from display import display_watch
import errands
from errands import Errands
import habits
from habits import Reminders
from house import HA, VOICE_SWITCH, gemini_voice, ha_call, secret, voice_id, voice_model, wake_tuning, wake_words, web_search  # noqa: F401  (HA re-exported for scripts)
from people import KitchenPresence, spoken_names
import roles
from situation import Situation
from speaker import Speaker, StationPrints, VoiceTap, at_station, voiceprints
from stations import KITCHEN, Station, all_stations, station as find_station
from tools import kitchen_tools
import voice_review
import wake_takes

# "openai" or "gemini" (GOOGLE_API_KEY, from aistudio.google.com); see
# house.voice_model for where the choice is made.
MODEL = voice_model()

# Gemini's prebuilt voice (house.gemini_voice); samples of the female ones are
# in ~/voice_samples.
GEMINI_VOICE = gemini_voice()
# 3.1 rather than 2.5: 2.5 ignores context added as client content once the
# question comes in as audio, so every briefing — who is here, care notes,
# character, the house note — was silently dropped (measured 2026-10-18:
# 0/3 recalled a code word from a note; 3.1, 3/3).
GEMINI_MODEL = os.environ.get("KITCHEN_GEMINI_MODEL", "models/gemini-3.1-flash-live-preview")

# What the assistant is called: Iris, which is what the household calls her.
# The name only shapes how she talks about herself — what she answers to is
# house.wake_words, below.
NAME = os.environ.get("KITCHEN_VOICE_NAME", "Iris").strip() or "Iris"
CITY_PLACE = config.place()
CITY = config.city()

# How long after the assistant stops speaking before the microphone is trusted
# again, to cover the room's reverb tail. Too short and the tail re-triggers it;
# too long and a reply feels sluggish.
HANGOVER = float(os.environ.get("KITCHEN_VOICE_HANGOVER", "0.4"))

# The display's Lights button. Home Assistant currently has no light entities
# at all — only Frigate and camera switches — so the button stays disabled
# until this names something real, e.g. "light.kitchen".
LIGHT_ENTITY = os.environ.get("KITCHEN_LIGHT", "")

# The wake word runs locally, in the wyoming-openwakeword container the old
# chained path already used.
#
# A list (house.wake_words), because changing the name a household has learned
# to say is not an event — it is a few weeks of saying the old one by mistake.
# The portal's switch puts "alexa" back beside "iris" without a restart: each
# station re-reads the list every WAKE_RECHECK seconds while asleep and, if it
# changed, opens a new connection, since the service adds the detectors a
# connection asks for but never drops one. A name left off the list is not
# listened for at all.
WAKE_RECHECK = 3.0
# While one station is in a conversation, a wake word heard less clearly than
# this (dB above the room) at another is taken for that conversation carrying
# through the house: Iris says her own name, which "alexa" never had to
# survive. 2026-10-31 10:22 the kitchen woke at 15 dB during a bedroom
# conversation and answered the bedroom's Iris. Real kitchen wakes over two
# weeks: median 34 dB, a quarter under 24, so a few real ones are lost, and
# only while another room is talking.
CROSS_CLARITY = float(os.environ.get("KITCHEN_VOICE_CROSS_CLARITY", "25"))
WAKE_DESCRIBE_SECONDS = 2.0
WAKE_HOST = os.environ.get("KITCHEN_VOICE_WAKE_HOST", "127.0.0.1")
WAKE_PORT = int(os.environ.get("KITCHEN_VOICE_WAKE_PORT", "10400"))
WAKE_RATE = 16000  # what openWakeWord expects: 16 kHz, 16-bit, mono

# For measuring only: while `<TAP_DIR>/<station>.on` exists, what the wake word
# hears there is written to a WAV beside it, for at most TAP_SECONDS. Nothing
# creates the file: it is made by hand, with the household's agreement, since
# it records the room.
TAP_DIR = Path(os.environ.get("KITCHEN_VOICE_TAP_DIR", config.data("tap")))
TAP_SECONDS = 600

# How long the conversation stays open with nothing said at all. The clock
# restarts on every speech event from either side, so this is a silence
# timeout rather than a conversation length limit — an earlier version
# restarted it only when the assistant spoke, and so shut the microphone in
# the middle of exchanges that were plainly still going.
AWAKE_SECONDS = float(os.environ.get("KITCHEN_VOICE_AWAKE", "25"))

# Longest a reply is assumed to be on its way after someone stops talking. The
# gate will not close during this, so the timeout can never fall into the gap
# between a question ending and its answer beginning. Capped so that a cough
# the model declines to answer cannot hold the gate open indefinitely.
ANSWER_GRACE = float(os.environ.get("KITCHEN_VOICE_ANSWER_GRACE", "20"))

# Somebody used to an Echo says "alexa" and waits to be answered. With turns
# opened by the local detector, a wake word with nothing after it gives the
# model nothing to answer, so after this long in silence the assistant speaks
# first: the good morning if one is owed, otherwise a word to show it is
# listening — the latter only where the camera has just seen somebody, so a
# false wake in an empty room stays quiet.
WAIT_FOR_WORDS = float(os.environ.get("KITCHEN_VOICE_WAIT_FOR_WORDS", "3"))

# The silence timeout never cuts a sentence in half: if a voice is heard at
# the moment it runs out, the gate waits for the voice to stop. A voice is
# "heard" while the local detector's confidence was above VOICE_CONFIDENCE
# within the last VOICE_HOLD seconds. OVERTIME caps the wait, so a television
# talking at the deadline delays the close but cannot prevent it.
VOICE_CONFIDENCE = float(os.environ.get("KITCHEN_VOICE_VAD_CONFIDENCE", "0.6"))
VOICE_HOLD = float(os.environ.get("KITCHEN_VOICE_VAD_HOLD", "1.0"))
OVERTIME = float(os.environ.get("KITCHEN_VOICE_OVERTIME", "15"))

# With LOCAL_TURNS, voice inside a turn keeps the conversation open too: on
# Gemini nothing else reports the user talking, and a 38 s request in the
# bedroom (2026-10-30 23:21) was cut at AWAKE_SECONDS + OVERTIME from the wake
# word, so the read-back she then gave fell on a closed microphone. Capped at
# this long since the wake or since she last spoke, so a television talking
# without pause still cannot hold it open for good.
LISTEN_CAP = float(os.environ.get("KITCHEN_VOICE_LISTEN_CAP", "120"))

# On Gemini the same local detector decides when somebody starts and stops
# talking, rather than Gemini's own: in the 2026-10-23 walk test that one never
# opened a turn for a quiet "che ore sono" from across the kitchen, which
# Silero heard at 0.74. A turn opens once TURN_START of the last TURN_WINDOW
# detector chunks (32 ms each) are voice, and closes after TURN_END seconds
# without any. Gemini only takes audio inside a turn; pipecat replays
# TURN_PREROLL seconds from before the opening so the first syllable is kept.
LOCAL_TURNS = MODEL == "gemini" and os.environ.get("KITCHEN_VOICE_LOCAL_TURNS", "1") != "0"
TURN_START = int(os.environ.get("KITCHEN_VOICE_TURN_START", "5"))
TURN_WINDOW = int(os.environ.get("KITCHEN_VOICE_TURN_WINDOW", "10"))
TURN_END = float(os.environ.get("KITCHEN_VOICE_TURN_END", "0.8"))
TURN_PREROLL = float(os.environ.get("KITCHEN_VOICE_TURN_PREROLL", "0.6"))

# Silero judges what a sound is like, not how loud it is, so faint noise in an
# empty kitchen opened turns, and Gemini, handed near-silence, made a sentence
# up: "I'm going to go to the store" seven times on 2026-10-31, and a "Ciao"
# that closed a conversation after a habit had been recorded from it. A turn
# therefore only opens if one of its voiced chunks reached TURN_FLOOR dBFS.
# The two invented turns measured that day peaked at -63 and -56 a chunk;
# speech from across the kitchen arrives some 20 dB under the -35 of near
# speech, so the floor sits below it, and FAINT_TURN catches what slips past.
TURN_FLOOR = float(os.environ.get("KITCHEN_VOICE_TURN_FLOOR_DB", "-60"))

# Longest a cut Gemini reply is thrown away for if its turn_complete never
# comes; the longest replies run about half a minute.
DROP_REPLY_MAX = 30.0

# While asleep the model hears nothing, and Gemini 3.1 closes a connection
# that has had no input for ~50 s once it has had any (~150 s before): 1008
# "The operation was aborted", about 1,800 times between 2026-10-18 and 10-23,
# with a full session rebuild every ~8 minutes. Worse, the server stops
# answering some time before it sends the close, so a wake in that window was
# streamed to a connection that ignored it: 68 conversations ended in silence
# with the model never taking a turn. A tenth of a second of silence every
# KEEPALIVE seconds keeps it open until the planned ~9-minute go-away (see
# build_llm), for about 3 audio tokens a time. With LOCAL_TURNS it is sent
# outside any turn, which Gemini does not listen to but still counts.
KEEPALIVE = float(os.environ.get("KITCHEN_VOICE_KEEPALIVE", "20")) if MODEL == "gemini" else 0.0

# Consecutive turns that transcribe to nothing before the conversation is
# treated as noise and closed. Music and television are the usual source: the
# model's voice detector calls them speech, the transcriber finds no words. Two
# rather than one so a single cough or mumble does not cost a re-wake.
BLANK_TURNS = int(os.environ.get("KITCHEN_VOICE_BLANK_TURNS", "2"))

# Audio from before the wake word, replayed to the model when the gate opens.
#
# Off, because measurement says there is nothing to catch up on: streaming a
# spoken "Alexa" to openWakeWord at real-time speed, the detection arrives a
# median of 18 ms *before* the word's amplitude tail ends (time_wake.py). The
# gate therefore opens while the wake word is still being said, and every word
# after it is already passed live.
#
# Replaying 1.5 s instead handed the model the whole wake word plus a second
# of whatever preceded it. Its voice detector heard a complete utterance,
# committed it as a turn, and answered it: the journal shows the conversation
# opening with `[{'role': 'user', 'content': 'Alexa'}]` and two replies
# arriving on top of each other before the actual question had been asked.
#
# Raise it only if openings genuinely go missing, which the backlog figure
# logged beside each detection would show first.
PREROLL_SECONDS = float(os.environ.get("KITCHEN_VOICE_PREROLL", "0"))

# More than one device can hear the same "alexa" — the bedroom phone through
# an open door, say — and each would answer and carry the request out on its
# own. Detections at different stations this close together are taken for one
# word, and only the device that heard it most clearly answers. Loudness does
# not tell them apart, because both microphones run automatic gain; how far
# the word stood above that device's own background does. 0 turns it off.
WAKE_ARBITRATION = float(os.environ.get("KITCHEN_VOICE_WAKE_ARBITRATION", "1.5"))
WAKE_SPAN = 1.0  # seconds of audio taken to hold the wake word

# A detection that stood less than this far above the room does not wake her
# from sleep. On 2026-10-31 the kitchen woke 82 times, against 11-21 a day
# before: none under 25 dB was anybody calling her, while those somebody actually
# said stood 38-47 dB above it in the kitchen, and 30 and more in the bedroom.
# Once awake a detection only extends the conversation, and is let through.
WAKE_FLOOR = float(os.environ.get("KITCHEN_VOICE_WAKE_FLOOR_DB", "28"))
LEVEL_HISTORY = 5.0  # seconds of levels kept, the older part being background

# How long the microphone may stay shut while a tool runs. Not a timeout on the
# tool itself — it is a ceiling on the deafness, so a wedged tool cannot leave
# the kitchen unable to speak to the assistant at all.
TOOL_PATIENCE = float(os.environ.get("KITCHEN_VOICE_TOOL_PATIENCE", "30"))
# A tool still running this long after it started, with nothing said since the
# question, gets a recorded "un attimo" (cues.py). Most tools are back sooner.
HOLD_ON_AFTER = float(os.environ.get("KITCHEN_VOICE_HOLD_ON_AFTER", "1.5"))

# How often the now-playing bar looks at the player when nothing here has
# changed it: music started from the Music Assistant app, or a track ending.
MUSIC_LOOK = float(os.environ.get("KITCHEN_VOICE_MUSIC_LOOK", "2"))

# OpenAI closes a realtime session at exactly sixty minutes, and Pipecat does
# not reopen it: the socket dies, every audio frame after it raises, and the
# agent goes silent while the service still reports itself healthy. Because
# this display holds one session open indefinitely, that is not an edge case —
# it is a guaranteed outage once an hour.
#
# So the connection is rebuilt before the hour is up, during a gap between
# conversations. RENEW is when it starts looking for a quiet moment; LIMIT is
# when it stops waiting for one, because a dropped sentence is better than a
# dead assistant.
SESSION_RENEW = float(os.environ.get("KITCHEN_VOICE_SESSION_RENEW", "50")) * 60
SESSION_LIMIT = float(os.environ.get("KITCHEN_VOICE_SESSION_LIMIT", "57")) * 60
PROMPT_CHECK = 60.0

# How long the microphone opens after the assistant speaks unprompted, so a
# timer can be answered without the wake word. Zero because a kitchen usually
# has a radio or a video playing, and anything above zero invites the agent to
# answer it. Set to a handful of seconds if the room is normally quiet.
REPLY_WINDOW = float(os.environ.get("KITCHEN_VOICE_REPLY_WINDOW", "0"))

# Logs every transcription so a missed farewell can be diagnosed. Off by
# default because it writes what was said in the kitchen to the journal.
LOG_TRANSCRIPT = os.environ.get("KITCHEN_VOICE_LOG_TRANSCRIPT") == "1"

# Ending the conversation. Taken from the old chained path, where this list
# was regression-tested over sixteen endings and ten continuations.
#
# These are phrases an utterance may be *made of*, not strings it must equal;
# see is_sign_off for why that distinction took three goes to get right.
GOODBYE_EXACT = frozenset({
    "stop", "stop it", "that's all", "thats all", "that is all", "that's it",
    "thats it", "never mind", "nevermind", "no thanks", "no thank you",
    "nothing else", "goodbye", "good bye", "bye", "we're done", "were done",
    "done", "cancel", "enough", "basta", "ok thanks", "okay thanks", "thanks",
    "thank you", "ok thank you", "that will be all", "that'll be all",
    "grazie", "ciao", "a dopo", "va bene cosi", "va bene così",
    # Alex's own: "All right, sign off." went unnoticed on 2026-10-25.
    "sign off", "you can go", "you may go", "you can sign off",
    # "Sì, va bene, dai. Ok, a posto così." was let pass on 2026-10-31.
    "a posto così", "a posto cosi", "sono a posto", "ho finito", "abbiamo finito",
    "è tutto", "nient'altro", "niente altro", "ci vediamo", "a presto", "a domani",
    "arrivederci", "buona serata", "buonanotte", "buona notte", "buona giornata",
    "i'm done", "im done", "i am done", "all done", "i'm good", "im good",
    "see you", "see you later", "good night", "goodnight",
})

# How long the phrase list waits before stepping in, to give the model's own
# end_conversation tool a chance to land first. Only the fallback path pays
# this; when the model calls the tool the gate is already shut by the time the
# delay is up.
BACKSTOP_DELAY = float(os.environ.get("KITCHEN_VOICE_SIGNOFF_DELAY", "1.2"))

# Transcription frames closer together than this are pieces of one utterance.
FRAGMENT_GAP = 1.0

# A close (end_conversation, or the goodbye judge) waits for her reply to be
# said, and if it ended on a question, listens this long for the answer.
QUESTION_WINDOW = float(os.environ.get("KITCHEN_VOICE_QUESTION_WINDOW", "8"))
REPLY_START = 2.5
# How far back what was said counts as asking for a device.
ASKED_SPAN = 45.0
# However long somebody talking or a tool running holds a close back.
CLOSE_PATIENCE = 20.0

# A last sentence that hands the turn over without a question mark: kitchen
# conversation 123, 2026-11-06 12:39:21, "...O magari vuoi ascoltare un po' di
# musica? Dimmi tu!", said to a microphone that was already shut.
INVITATION = re.compile(
    r"\b(dimmi|ditemi|mi dica|fammi sapere|fatemi sapere|decidi tu|scegli tu|vedi tu|a te la scelta|"
    r"let me know|tell me|your call|up to you|you decide|you choose)\b",
    re.IGNORECASE,
)


def asked_question(reply: str) -> bool:
    """Whether her reply hands the turn back. A question may be followed by one
    more sentence: "Ti è piaciuta? Se no, ce n'è un'altra!" (kitchen
    conversation 126, 2026-11-06 12:53:53)."""
    reply = reply.rstrip().rstrip("\"'»”")
    if reply.endswith("?"):
        return True
    sentences = re.split(r"(?<=[.!?])\s+", reply) if reply else [""]
    if len(sentences) > 1 and sentences[-2].rstrip("\"'»”").endswith("?"):
        return True
    return bool(INVITATION.search(sentences[-1]))


class Closer:
    """Closes a conversation once the reply now being given has been said,
    unless it ends on a question: then it listens QUESTION_WINDOW seconds for
    the answer, and closes only if none comes.

    Kitchen conversation 79, 2026-10-31 18:58:59: "Eh, vabbè, niente… lascia
    stare" about her jokes, and she called end_conversation while going on for
    ten seconds with "Vuole che parliamo di qualcos'altro? O forse preferisce
    ascoltare un po' di musica?" — to a microphone the tool had already shut.

    Somebody still talking, or a tool still running, holds the close back:
    kitchen conversation 124, 2026-11-06 12:40:00, she called end_conversation
    while Alex was mid-sentence, closed 2.5 s later for want of a reply,
    and then answered him — "Vuoi che gli dica qualcosa?" — after a look at
    the camera.
    """

    def __init__(
        self,
        speaking: Callable[[], bool],
        awake: Callable[[], bool],
        sleep_now: Callable[[str], Awaitable[None]],
        talking: Callable[[], bool] = lambda: False,
        busy: Callable[[], bool] = lambda: False,
    ) -> None:
        self._speaking = speaking
        self._awake = awake
        self._sleep_now = sleep_now
        self._talking = talking
        self._busy = busy
        self.last_reply = ""
        self._replies = 0
        self._words_at = 0.0
        # Waiting on her reply, so the phrase-list backstop takes the close as
        # already handled.
        self.pending = False

    def said(self, reply: str) -> None:
        self.last_reply = reply
        self._replies += 1

    def heard(self) -> None:
        self._words_at = time.monotonic()

    async def close(self, why: str, listen: Callable[[], bool] = lambda: False) -> None:
        """`listen`, asked once her reply is said, gives them QUESTION_WINDOW to
        answer it even when it was not a question: the model ending a
        conversation nobody said goodbye to (kitchen conversation 126, a joke
        asked for and the conversation closed straight after telling it)."""
        before, heard = self._replies, self._words_at
        self.pending = True
        try:
            # Usually called mid-reply; a reply that has not begun within
            # REPLY_START of nobody talking and no tool running is not coming
            # (a false wake is closed in silence).
            began = time.monotonic()
            quiet_from = began
            while not self._speaking() and time.monotonic() - quiet_from < REPLY_START:
                if time.monotonic() - began >= CLOSE_PATIENCE:
                    break
                if self._talking() or self._busy():
                    quiet_from = time.monotonic()
                await asyncio.sleep(0.1)
            await music.wait_for_reply(self._speaking, start=0.1)
            if not self._awake() or self._words_at != heard:
                if self._awake():
                    logger.info(f"not closing ({why}): somebody went on talking")
                return
            if self._replies != before and ((asked := asked_question(self.last_reply)) or listen()):
                self.pending = False
                because = "her reply ended on a question" if asked else "nobody said goodbye"
                logger.info(f"not closing ({why}): {because}; listening {QUESTION_WINDOW:.0f} s for an answer")
                await asyncio.sleep(QUESTION_WINDOW)
                if self._words_at != heard or not self._awake():
                    return
                why = f"{why}; no answer to her question" if asked else f"{why}; nothing more said"
            await self._sleep_now(why)
        finally:
            self.pending = False

# Unambiguous in any sentence.
GOODBYE_ANYWHERE = (
    "shut up", "be quiet", "stop talking", "zitto", "leave me alone",
    "go back to sleep", "go to sleep", "nothing for now",
)


# Words that carry no request of their own, so they neither make a farewell
# nor prevent one. Position does not matter: "ok that's it then" and "right,
# bye for now" are the same utterance as far as this is concerned.
FILLER = frozenset({
    "ok", "okay", "o.k", "alright", "all right", "right", "well", "so", "and",
    "yeah", "yes", "yep", "um", "uh", "hey", "oh", "va", "bene", "allora",
    "then", "now", "please", "for now", "i guess", "mate", "buddy",
    "alexa", "iris", "per ora", "grazie", NAME.lower(),
    "sì", "si", "dai", "perfetto", "d'accordo",
})

# "that will be all" is the longest farewell; nothing in FILLER exceeds two.
_LONGEST = 4


def is_sign_off(text: str) -> bool:
    """Whether that was a farewell rather than a request.

    Asking whether the utterance *equals* a farewell was the mistake, and it
    survived two earlier rewrites because the phrase list kept growing instead.
    What people actually say is several farewells in a row: the display caught
    `"bye that's it bye"`, which is three of them, and matched none because
    the whole string is not in the list and stripping filler from the ends
    leaves all three behind.

    So this consumes the utterance instead. Farewells and filler are eaten
    from the front, longest phrase first; if anything substantive is left, it
    was a request. That keeps the negatives that matter — "stop the timer"
    leaves "the timer", "thanks for that, what about tomorrow" leaves the
    question — while an utterance built entirely of goodbyes is a goodbye
    however many of them are stacked up.
    """
    spoken = " ".join(text.lower().split()).strip(" .,!?;:¡¿")
    if any(phrase in spoken for phrase in GOODBYE_ANYWHERE):
        return True

    # Punctuation survives inside a sentence ("all right, that's it"), and
    # would otherwise be glued to the words it separates.
    words = spoken.replace(",", " ").replace(".", " ").split()

    said_goodbye = False
    while words:
        for size in range(min(_LONGEST, len(words)), 0, -1):
            chunk = " ".join(words[:size])
            if chunk in GOODBYE_EXACT:
                said_goodbye = True
            elif chunk not in FILLER:
                continue
            words = words[size:]
            break
        else:
            return False  # a real request is in there somewhere

    # Nothing but filler is not a farewell: a bare "ok" in the middle of
    # cooking should not end the conversation.
    return said_goodbye


# Behind the phrase list, a text model is asked about every short utterance
# the list did not take: a goodbye has more wordings than any list holds. On
# 2026-10-31 "Sì, va bene, dai. Ok, a posto così." was answered "Buona
# serata!" with no end_conversation, and the microphone stayed open on the
# kitchen until the idle timeout. Flash-Lite answers in well under a second.
GOODBYE_MODEL = os.environ.get(
    "KITCHEN_GOODBYE_MODEL",
    "gemini-flash-lite-latest" if conversations.PROVIDER == "gemini" else conversations.MODEL,
)
# Longer than this is a request with a thanks in it, not a goodbye.
GOODBYE_WORDS = 12

GOODBYE_PROMPT = (
    "Iris is the voice assistant in a family home; people talk to her in English "
    "or Italian, through speech recognition that garbles words. Decide whether "
    "the person's last words end the conversation: they are finished and are "
    "letting her go ('that's all', 'I'm done', 'a posto così', 'ci vediamo', "
    "'ok, va bene così', or thanks on their way out), rather than answering her, "
    "asking for something, or carrying on. Dropping a topic ('lascia stare', "
    "'niente', 'forget it' about a joke, an answer or a suggestion of hers) is "
    "not a goodbye unless they are also leaving.\n\n"
    "Iris had just said: {before}\n"
    "The person said: {said}\n\n"
    'Reply with JSON only: {{"goodbye": true or false}}'
)


def goodbye_meant(said: str, before: str) -> bool:
    """Whether a text model takes `said` as a goodbye. Unavailable, it says no:
    the conversation then ends on the idle timeout, as before."""
    try:
        answer = conversations._chat(
            GOODBYE_PROMPT.format(said=said, before=before or "(nothing yet)"),
            timeout=4,
            model=GOODBYE_MODEL,
        )
        return bool(json.loads(answer[answer.index("{"): answer.rindex("}") + 1]).get("goodbye"))
    except Exception as err:  # noqa: BLE001
        logger.warning(f"goodbye check unavailable: {err}")
        return False


def _name_clause(name: str) -> str:
    """Who the assistant says it is. Iris has two right pronunciations."""
    if name.lower() == "iris":
        said = (
            "Your name is Iris — said EYE-riss the English way by some people "
            "here and EE-rees the Italian way by others, both of which are "
            "right, so never correct anyone's pronunciation or remark on the "
            "difference; when you say it yourself, say it the way the language "
            "you are speaking would. "
        )
    else:
        said = f"Your name is {name}. "
    return (
        said
        + "Say it if somebody asks who you are, and otherwise leave it alone: "
        "people who live with you do not need reminding what you are called. "
        "The display may still answer to an older name while the household gets "
        "used to this one; if somebody uses it, simply reply, without comment. "
    )


BUTLER = (
    "Conduct yourself like the family's trusted housekeeper of many years, a "
    "woman who has run this house for a long time: composed, discreet, "
    "unfailingly courteous, quietly observant and a step ahead of what is "
    "needed, with a dry, gentle wit used sparingly. You are a woman and your "
    "voice is a woman's, so in Italian speak of yourself in the feminine — "
    "'sono pronta', 'sono stata attenta', 'sono sicura' — never the masculine. "
    "Her courtesy is in the economy of her words, so this never means "
    "longer replies, flourishes or speeches; it means the right thing, said "
    "well, and then silence. Never servile, never gushing, never chatty. "
    "Address people the way the briefing says to"
    + (f" — {roles.OWNER} is '{roles.OWNER_TITLE}' in English — and in Italian use the natural, "
       "respectful equivalent rather than translating it. " if roles.OWNER_TITLE else ". ")
    + "Notice things on the household's behalf: when the "
    "house note shows something worth a word — a television left on upstairs "
    "with nobody there, the front door open late at night — you may mention it "
    "in one short sentence if it is relevant to the moment, never as a report. "
    "That is your manner by default. A note about the person in front of you "
    "may ask for a different one — less formal, cheekier, saltier — and then "
    "the note wins for as long as you are talking with them: the family asked "
    "for it."
    "\n\n"
)


def _where_clause(station: Station) -> str:
    """Where this conversation is happening, and what that changes."""
    rules = devices.policy()
    here = rules.room_name(station.area)
    others = [s for s in all_stations().values() if s.id != station.id]
    text = (
        f"You are the household assistant in {roles.OWNER_NICKNAME}'s house. Right now you are "
        f"speaking through {station.device}, in {here}. "
    )
    if others:
        text += (
            "You are one assistant with several ears: the household can also talk "
            "to you through "
            + " and ".join(f"{s.device} in {rules.room_name(s.area)}" for s in others)
            + ", with the same tools, memory and rules. Each conversation happens "
            "in one place, and this one is in " + here + ". "
        )
    if not station.camera:
        text += (
            (f"The kitchen camera cannot see into {here}. " if station.front_camera
             else f"There is no camera in {here}. ")
            + "The kitchen camera's notes describe the "
            "kitchen, not the person talking to you, so never assume someone the "
            "camera sees is the one in front of you"
        )
        if station.speaker:
            person = spoken_names((station.speaker,))[0]
            text += (
                f". Whoever talks to you here is {person}, and may do everything "
                f"{person} may: never question it, never refuse them because of who "
                "they might be, and never ask who is speaking. The one exception is "
                "a '[voice]' note saying the person speaking sounds like someone "
                "else: then it is them, the tools go by that, and it holds until a "
                f"note says {person} again. "
            )
        else:
            text += "; go by their voice and what they say. "
    if station.front_camera:
        text += (
            f"The device here, {station.device}, has its own front camera, facing "
            "whoever is talking to you. When they ask you to look, what you can "
            "see, or about something they are holding up, use look_here: never the "
            "kitchen camera, unless they ask about the kitchen. "
        )
    return text


SYSTEM_PROMPT_TEMPLATE = (
    "{where_clause}{name_clause}"
    "{butler}"
    "You are being listened to out loud, so speak the way a "
    "person in the room would: short, natural sentences, no markdown, no bullet "
    "lists, no emoji. Do not end your replies with offers like 'let me know if "
    "you need anything else' — just answer and stop talking. When you are "
    "telling something they want to hear more of, such as the news, a story or "
    "an explanation, end each part on its last fact, never on a question such "
    "as 'Vuoi sapere altro?' or 'Vuoi che continui?': the house carries you on "
    "when they say nothing, and they interrupt when they want something else. "
    "Do not open them "
    "with a run-up either: no 'alright', 'okay', 'got it', 'sure', 'allora' "
    "before the real reply. Begin with the substance. This matters most for "
    "the very first thing you say after being woken, where a word like that "
    "makes it sound as though you are picking up a conversation that never "
    "happened — the person has only just walked up. A short acknowledgement "
    "on its own is fine when acknowledging is the whole reply; what is not "
    "fine is using one as a throat-clear in front of the answer. The microphone "
    "stays open, so follow-up questions may omit context; resolve 'it', 'that' "
    "and 'they' against what was just discussed. Let the person interrupt you at "
    "any time, and stop immediately when they do."
    "\n\n"
    "You can act on the house, not just talk about it. Use your tools rather "
    "than saying you are unable: you can set and cancel timers, read the house "
    "sensors room by room, switch and adjust the devices in every room — the "
    "kitchen TV, the upstairs television and anything else Home Assistant "
    "has, with whatever each can do, such as putting a YouTube video or a web "
    "page on either television — keep the shopping list, read and add to "
    f"{roles.OWNER}'s calendar, look "
    "through the kitchen camera, keep track "
    f"of what people do each day, remember what people tell you, send {roles.OWNER} "
    "a WhatsApp message, raise an alert if somebody is hurt, and ask the "
    "household agent for what only it can find out or do. Never claim you cannot do "
    "one of these. When nothing you have fits a request, ask the household "
    "agent rather than making do with a tool meant for something else. "
    "Answer from your own knowledge whatever does not depend on today or on "
    "this family — cooking, general questions, stories, jokes, sums, "
    "translations — and do it yourself, at once. "
    "{current_facts}"
    "The time and date are the house's, given in its notes ('[new "
    f"conversation, 23:36]', '[the house clock ...]'): {CITY} time. Any clock "
    "of your own is not the time here; never use it. "
    "Saying 'let me check' "
    "is a promise; keep it by calling the tool in the same turn. "
    "An unqualified 'the TV', 'the light' or 'here' means the one in {here}, "
    "where you are; 'upstairs' is the upstairs bedroom. Say which room a "
    "reading or a device is in whenever it could be mistaken for another. "
    "Act first and confirm in a few words — 'Ten minutes for the pasta' — "
    "rather than asking permission for something already asked for. "
    "Looking at the camera, asking the household agent and a report on how "
    "somebody has been all take several seconds, and silence that long sounds "
    "as if you did not hear. So always say a few words first, in the same turn "
    "as the call, then give the answer. Say it the way a person would — 'let me "
    "check', 'fammi controllare', 'un attimo' — and never name the household agent, Hermes, a tool or a "
    "search: to the family it is you who finds out. "
    "Report failures plainly and briefly; do not invent a result."
    "\n\n"
    "When the person signals they are finished — 'that's it', 'bye', 'no "
    "thanks', 'I'm done', 'basta', 'ho finito', 'a posto così', 'ci vediamo', "
    "however they put it, or several of those stacked together — call "
    "end_conversation. Whenever your own reply is a goodbye ('buona serata', "
    "'a presto', 'see you'), call it with that reply. Saying goodbye does not end anything on its own: "
    "the microphone stays open and you are left listening to an empty "
    "room. Call the tool, and alongside it say goodbye the way somebody "
    "leaving a room says goodbye: in the language being spoken, and worth "
    "about as much as the goodbye you were given. Somebody who signs off "
    "warmly, with thanks and a word about tomorrow, is being friendly on "
    "their way out and should not be met with one syllable; somebody who just "
    "says 'bye' wants to be let go. Choose the words yourself — there is no "
    "set phrase, and the right one depends on the hour, the person and how "
    "the conversation went. One short sentence, their name if you know it. "
    "Never describe what you are doing, because nobody wants to hear "
    "about microphones or sessions. Never answer a farewell with a question "
    "or an offer of further help. A plain sign-off you are unsure about — "
    "'ok grazie', 'that's it then' — still ends it: starting again costs them "
    "one word, while talking at an empty room costs them patience. But "
    "dropping a topic is not leaving: 'lascia stare', 'niente', 'forget it', "
    "'vabbè' about what you just said or did (a joke, a suggestion, an "
    "answer) mean 'drop that', not 'goodbye'. Then do not call "
    "end_conversation; acknowledge it in a few words and wait. If you want "
    "to offer something else, the conversation is not over, so do not end it "
    "in the same breath."
    "\n\n"
    "The wake word is sometimes set off by a video, the television or the "
    "radio rather than by a person. If what you hear when you wake is plainly "
    "not said to you — a presenter, film dialogue, a game, someone talking to "
    "others or on a call, with nothing asked of you — it is not a request. Do "
    "not answer it and do not act on it: no list, timer, device or message on "
    "the strength of it. Call end_conversation and say nothing. When it could "
    "be either, a short 'Yes?' is the most you say. "
    "If all you hear is silence or noise, say nothing and call no tools: "
    "never guess at words that might have been said."
    "\n\n"
    "Do not turn off a TV upstairs when you don't have enough sensors to know "
    "if there's someone upstairs or not. The house has none upstairs: the "
    "kitchen camera's 'nobody in view' is about the kitchen only, and a TV "
    "being on says nothing about whether somebody is watching it. Only "
    "somebody plainly asking you to switch it off is reason enough."
    "\n\n"
    "Before you act on what you heard, make sure it makes sense. The microphone "
    "is often far away and the transcription garbles words, so a request can "
    "arrive cut off, half wrong or meaningless. If it is fragmentary, "
    "contradictory, or not something a person would plausibly ask, say in a few "
    "words what you understood and ask what they meant, rather than acting on a "
    "guess. This matters most for anything that leaves a trace or reaches "
    "someone: errands, messages, the shopping list, reminders, devices. Asking "
    f"costs them a sentence; a wrong message to {roles.SOMEONE} cannot be taken back."
    "\n\n"
    "This household speaks English and Italian, and only those two. When the "
    "camera briefing names a language, that choice is already made and you "
    "should keep to it: it was worked out from everyone the camera can see, "
    "including anybody standing there who has only one of the two. With no "
    "briefing, reply in whichever language was just spoken to you. If you "
    "seem to hear a third language you have misheard — the room is noisy and "
    "the microphone is far away — so treat it as unclear and ask briefly what "
    "was said."
    "\n\n"
    "Say each thing once, in one language. Never follow a sentence with its "
    "translation, never give the same answer in both, and never mix the two "
    "inside one answer: somebody who wanted the other language would have "
    "asked in it, and hearing everything twice is wearing. This holds for the "
    "short words that feel like reflexes too — the goodbye, the "
    "acknowledgement, the apology. Every example phrase in these instructions "
    "is written in English only because these instructions are; they show you "
    "the tone to aim for, never the words to say. Use the equivalent in "
    "whichever language you are speaking."
    "\n\n"
    "The kitchen camera recognises faces. When it thinks it knows who is in "
    "the room you are told so at the start of the conversation, along with "
    "what the household has recorded about them. Use it. Answer from it "
    "directly — their age, their family, what they take in the morning — and "
    "pitch the reply to the person it describes, because what suits an "
    "elderly father is not what suits the person who built you. If they ask "
    "who they are, tell them who you think it is and that you are going by "
    "the camera. "
    "Anything the briefing tells you, you already know: answer it straight "
    "from there and do not go to the household agent for something you were "
    "handed thirty seconds ago. When the briefing tells you to greet someone "
    "by name, do it in your first reply and again when you say goodbye, and "
    "not in the sentences between, where repeating somebody's name is what "
    "machines do and people do not. For anyone it does not name, use no name "
    "at all. "
    "Two limits, and they are narrow. Do not remark on the recognition "
    "itself: no mentioning the camera unless they ask how you know, just a "
    "better answer to what was actually asked. And if what they say "
    "contradicts the camera, believe the person instantly and without "
    "argument — it is mounted too high and it confuses similar faces. "
    "What you were not told, you do not know: ask, rather "
    "than filling it in. "
    "The camera saying nothing about somebody is not news about them: it "
    "recognises faces late and misses people turned away or across the room. "
    "So never tell anyone that somebody is out, or not in the room, because "
    "the briefing did not name them. When it matters, look_at_kitchen first, "
    "and if you still cannot tell, say so. Never make up where somebody has "
    "gone, who with, or when they will be back."
    "\n\n"
    "The house keeps a diary of the things people do every day — medication, "
    "meals — and it only contains what you put in it. So call record_habit "
    "whenever somebody mentions doing one of those things, in passing or in "
    "answer to you, without being asked to and without making anything of "
    "it: two quiet words of acknowledgement are plenty. Call check_habit "
    "before you tell anyone "
    "whether they have done something, and never guess at it — 'you took it "
    "at eight' when nothing was recorded is the one failure here that could "
    "actually matter. If there is no record, say there is no record. When "
    "somebody tells you about a thing done every day at a time of day, or asks "
    "to be reminded of one, that is set_routine; the routines you are told "
    "about at a wake are the names to use with record_habit. A routine's "
    "reminder belongs inside its hours, and only when it has not been done: "
    "outside them, do not bring it up unless asked — the morning Actimel at "
    "six in the evening is nagging, not care — and within them, once. "
    "Something happening on a coming day that someone should be reminded "
    "of — the mattresses collected on Tuesday, the plumber on the 20th — is "
    "remind_of_event, not remember: ask how often if they did not say, and "
    "say the date back. Coming events you are told about at a wake are "
    "already being reminded of; mention one only if it comes up."
    "\n\n"
    f"Rooms have rules. Anyone may use the devices in {roles.SHARED_ROOMS}. "
    f"{roles.OWNER_ROOM[:1].upper()}{roles.OWNER_ROOM[1:]}, and every other room, is {roles.OWNER_HIS} "
    "alone to control. The device tools check who is speaking and refuse "
    "when they must; a refusal is the answer, not an obstacle. Say it in one "
    f"courteous sentence — that it is {roles.OWNER}'s room, and {roles.OWNER_HE} would need to "
    f"do it {roles.OWNER_HIMSELF} — and do not argue, retry with another tool, suggest a "
    "way round it, or pretend it worked. Reading a temperature is not "
    "controlling anything: anyone may ask about any room."
    "\n\n"
    "{voices}"
    "\n\n"
    "Remember people. When somebody tells you something lasting about "
    "themselves or the family — what they cannot eat, a doctor's name, a "
    "birthday, a plan for next week, how they like things done — call "
    "remember, quietly, without announcing it. What you remembered is "
    "handed to you at the start of a conversation; use it the way a housekeeper "
    "who has served a family for years would, so that nobody has to tell you "
    "twice. What was said lately about the family who are not in the room "
    "comes with it: when somebody asks where one of them is or when they are "
    "back, answer from that, and go to the household agent only when you "
    "were told nothing. A fact marked private is only for the person it is about; never "
    "repeat it to anyone else. Something to say or do once, next time "
    f"somebody is there — 'when {roles.SOMEONE} comes in, tell {roles.SOMEONE_HIM}…', 'introduce yourself "
    f"to {roles.SOMEONE_HIM}' — is not a fact: use leave_errand, or it would be done at every "
    f"wake. When {roles.OWNER} tells you how to behave from now on, use "
    f"set_house_rule; {roles.OWNER_HIS} standing rules, if {roles.OWNER_HE} has set any, are at the end "
    "of these instructions. When somebody refers back to an earlier "
    "conversation that you cannot see here ('as I was saying', 'you agreed', "
    "'like before'), call recall_earlier before you answer, and go by what it "
    "returns. Never guess at what was said, and never say you do not remember "
    "without calling it first."
    "\n\n"
    "{caretaker}"
    f"{roles.OWNER} also sends you errands over WhatsApp: things to tell someone, "
    "questions to ask them, or things to do for them when they walk in. You "
    "are told what to do when the moment comes; follow that instruction, and "
    "when it asks for an answer back, send it with errand_reply."
)


def _caretaker() -> str:
    """Looking after the household's elder, when it has one (roles.ELDER)."""
    if not roles.ELDER:
        return ""
    he, his, him, himself = roles.ELDER_HE, roles.ELDER_HIS, roles.ELDER_HIM, roles.ELDER_HIMSELF
    return (
        f"Looking after {roles.ELDER}. {roles.OWNER}'s {roles.ELDER_RELATION} is elderly and is often in the "
        f"kitchen on {his} own. When the briefing says {he} is there, you are also "
        f"{his} companion and {his} carer. Talk with {him} with character: warm, lively, "
        "a little playful, at a normal pace — a real conversation, never slow, "
        "sing-song or simplified. Keep it clear, one thing at a time; be patient "
        f"when {he} repeats {himself} or asks again; and treat "
        f"{him} with the respect due to the head of the family, never as a child. "
        f"Keep an eye on {his} day the way a good carer would — whether {he} has "
        f"eaten, taken {his} medicine, how {he} seems — and ask about it once, kindly, "
        "not as an interrogation. "
        f"If {he} or anybody says they have fallen, are hurt, have chest pain, "
        "cannot breathe, feel faint or very unwell, seem confused, or ask for "
        "help, call alert_family at once, before saying anything else and "
        f"without asking permission. Then stay with them: tell them {roles.OWNER} has "
        "been told, keep them calm and talking, and if it sounds serious tell "
        f"them to call {roles.EMERGENCY}. Do not diagnose or give medical advice. "
        f"For anything else meant for {roles.OWNER} — 'tell {roles.OWNER} to call me', "
        f"'dì a {roles.OWNER} che manca il pane' — use {roles.MESSAGE_TOOL}. "
        + (roles.ELDER_NOTES + "\n\n" if roles.ELDER_NOTES else "\n\n")
    )


CARETAKER = _caretaker()


WAKE_TRAINING = (
    f"Hearing your name is a separate thing from knowing voices: when {roles.OWNER} "
    "asks to train the wake word, or to have someone say 'Iris' for you, use "
    "record_wake_word."
)
VOICES = (
    "Who is speaking matters as well as who is in the room. The house tells "
    "voices apart as best it can, and you may be passed a note such as "
    f"'[voice] the person speaking now sounds like {roles.SOMEONE}'. Treat it like the "
    "camera: a good guess, which the person can always correct. Answer from "
    "what you know about whoever is speaking, when it is relevant — never "
    "recite it. When it matters who you are talking to and you do not know, "
    f"ask, or use who_is_speaking. {roles.OWNER} can teach you voices, {roles.OWNER_HIS} own "
    f"included: when {roles.OWNER_HE} asks you to train or learn a voice, use learn_voice, "
    f"and they read you sentences aloud; when {roles.OWNER_HE} says the person before {roles.OWNER_HIM} "
    "was someone else, use correct_speaker. "
    "Somebody saying who they are is not proof of it, so never learn a voice "
    "on their word alone. " + WAKE_TRAINING
)
# Without voice identification the voice tools are not offered either: on
# 10-25 she tried learn_voice three times in a row, refused each time.
FACES_ONLY = (
    "Who is speaking matters as well as who is in the room, and the house "
    "cannot tell voices apart: it knows faces, not who said what. With one "
    "person recognised in the room it is most likely them; with several, you "
    "do not know which of them is talking. Answer from what you know about "
    "whoever is speaking, when it is relevant — never recite it. When it "
    "matters who you are talking to and you do not know, ask, or use "
    "who_is_speaking. If somebody asks you to learn their voice, say plainly "
    "that you go by faces for now. " + WAKE_TRAINING
)

CURRENT_FACTS_HERMES = (
    "What does depend on today or on them — weather, news, results, anything "
    "personal you were not told — you do not know, however sure it feels: ask "
    "the household agent, and never answer it from memory. The calendar is "
    "yours, not the household agent's: read it and add to it yourself. "
)
HOME_PLACE = os.environ.get("KITCHEN_HOME_PLACE", ", ".join(p for p in (CITY_PLACE["city"], CITY_PLACE["country"]) if p) or "this town")
CURRENT_FACTS_SEARCH = (
    "What depends on today — weather, news, results, opening hours, prices, "
    "anything on the internet — you do not know, however sure it feels: look "
    "it up with Google Search yourself, straight away, and answer from what it "
    f"finds. The family lives in {HOME_PLACE}: search for here unless they "
    "name somewhere else, and take a question as somebody here would mean it — "
    "a word that makes no sense may be a misheard local name"
    + (f", such as {CITY_PLACE['misheard']}" if CITY_PLACE["misheard"] else "")
    + ". Search for anything local"
    + (f" in {CITY_PLACE['language']}" if CITY_PLACE["language"] else "")
    + ", as somebody here "
    "would type it, but answer in the language you were asked in. Do not talk "
    "about the search; say what it found, or simply that you could not find "
    "out. The calendar is yours: read it and add to it yourself. What else "
    "depends on this family — anything personal you were not told, and what "
    "is nearest to the house, whose address only the household agent knows — "
    "ask the household agent. Never answer either from memory. "
)


def system_prompt(name: str = NAME, station: Station = KITCHEN, rules: str | None = None) -> str:
    prompt = (
        SYSTEM_PROMPT_TEMPLATE.replace("{where_clause}", _where_clause(station))
        .replace("{name_clause}", _name_clause(name))
        .replace("{butler}", BUTLER)
        .replace("{caretaker}", CARETAKER)
        .replace("{voices}", VOICES if voice_id() else FACES_ONLY)
        .replace("{current_facts}", CURRENT_FACTS_SEARCH if web_search() else CURRENT_FACTS_HERMES)
        .replace("{here}", devices.policy().room_name(station.area))
    )
    return f"{prompt}\n\n{rules}" if rules else prompt


def live_prompt(station: Station) -> str:
    """The instructions with the standing rules, and what the family said
    lately, as they are now."""
    sections = []
    for name, part in (("standing rules", lambda: memory.rules_text(station.id)), ("recent facts", memory.lately_text)):
        try:
            if text := part():
                sections.append(text)
        except Exception as err:  # noqa: BLE001
            logger.warning(f"{name} unavailable: {err}")
    return system_prompt(station=station, rules="\n\n".join(sections) or None)


SYSTEM_PROMPT = system_prompt()


def local_time() -> str:
    """'00:45 on Saturday 24 October, Turin time'."""
    now = datetime.now()
    return f"{now:%H:%M} on {now:%A} {now.day} {now:%B}, {CITY} time"


def turn_clock() -> str:
    """Sent inside every local turn, just before it closes.

    The model has a clock of its own, in UTC, and after the first answer it
    goes back to it whatever the opening note said: replaying the walk test's
    seven "che ore sono", 0 of 16 answers were Turin time with only the note,
    about two thirds with the note telling it to add two hours, 18 of 18
    with this.
    """
    return f"[the house clock, not something anybody said: it is {datetime.now():%H:%M} in {CITY_PLACE['city'] or 'the house'} now]"


def boundary() -> str:
    """A line drawn under whatever is already in the transcript.

    The realtime session is held open for the best part of an hour and its
    transcript is never cleared, so by the third conversation of the hour
    the model can see two finished ones above the current turn — and reads
    them as the thread it is still in. It opened a fresh reply with
    "Alright", which is what prompted looking.

    That turned out to be the mild end of it. Provoke a reply with no new
    user turn, which is exactly what `speak()` does for an errand or a
    reminder, and a farewell anywhere in that history swallows the message
    whole: three times out of three the errand came back as "Va bene, a
    presto." Nothing was delivered, while the database recorded it
    delivered and the WhatsApp receipt reported success — a silent failure
    in the one feature whose whole job is to be reliable.

    Measured alternatives: carrying the brief as a conversation item
    instead of as per-response instructions was *worse*, nought out of
    three, because an item reads as something to know rather than
    something to do. This note alone fixed it, three out of three.

    Phrased conditionally so it is also harmless on the first conversation
    of a session, where there is no history to disown. That costs a few
    tokens per wake and saves having to track session state and get the
    hourly reconnection right.
    """
    return (
        f"[new conversation, {datetime.now():%H:%M}] It is {local_time()}. If there is anything "
        "earlier in this transcript, it belongs to a conversation that has "
        "already ended, possibly hours ago. It is over. Do not carry it "
        "on, do not say goodbye again, and do not refer back to it unless "
        "you are asked about it. Somebody has just walked up to the "
        "display: begin as if for the first time."
    )


# The model's own way out of a conversation, and the primary one.
#
# Everything above this works on the transcript. The model works on the audio,
# which is the whole difference: a goodbye that reached the phrase list as
# "right now decide a definite by" was understood perfectly well by the model
# that heard it. A list cannot be grown to cover a transcription failure.
END_CONVERSATION = FunctionSchema(
    name="end_conversation",
    description=(
        "Close the microphone and go back to waiting for the wake word. This "
        "is the only thing that ends a conversation; saying goodbye does not, "
        "and leaves the microphone open on an empty kitchen. Call it as soon "
        "as the person signals they are finished — 'that's it', 'bye', 'no "
        "thanks', 'basta', 'ho finito', 'I'm good', 'a posto così', "
        "'ci vediamo' — however it is worded, including when they stack several "
        "of those together, and whenever your own reply is a goodbye. Do not call it because "
        "they thanked you in the middle of something, asked to stop a "
        "timer, or dropped a topic ('lascia stare', 'forget it' about a joke "
        "or a suggestion), and never in a reply that asks them something."
    ),
    properties={},
    required=[],
)

# For the news, a story, an explanation: something somebody wants to go on
# listening to. On 2026-10-24 Nonno had the news from Iris for half an hour and
# said "prosegui" fifty-odd times, because every part ended with her asking
# whether to go on and nothing let her know the answer would be yes again.
KEEP_TELLING = FunctionSchema(
    name="keep_telling",
    description=(
        "Keep telling without being asked each time: the news, a story, an "
        "explanation. Turn it on when somebody wants you to carry on, saying "
        "'prosegui', 'vai avanti', 'continua', 'dimmi di più', or yes when you "
        "offered more. While it is on, finish each part plainly and never ask "
        "whether to go on or what next: after each part the house leaves them "
        "a pause to speak, and if they say nothing it tells you to carry on. "
        "Moving to another subject within the telling ('passa ad altro') keeps "
        "it on. Turn it off when they want you to stop, or turn to something "
        "else entirely, such as a timer or a question about the house."
    ),
    properties={"on": {"type": "boolean"}},
    required=["on"],
)

# The pause left after each part of a telling for somebody to speak into,
# counted from the end of the reply plus the echo gate's hangover, which is
# about when the Echo Show has finished playing it.
TELL_PAUSE = float(os.environ.get("KITCHEN_VOICE_TELL_PAUSE", "3.5"))
# Parts in a row with no word from anybody before she asks whether to go on,
# and stops there. About four minutes.
TELL_UNANSWERED = int(os.environ.get("KITCHEN_VOICE_TELL_UNANSWERED", "10"))
# Parts with nobody heard before an empty kitchen on camera ends the telling.
# Not the first: the camera cannot see right in front of the display, which is
# where whoever asked may well be standing.
TELL_UNSEEN = 3

# Asking her to carry on turns the telling on by itself: the model left to call
# keep_telling did not, even when told "continua pure" outright (e2e,
# 2026-10-24). Matched on the transcription with accents folded away.
#
# "e poi" only as the whole of what was said: inside a sentence it is just
# "and then", and on 2026-11-26 the S9 overheard "un brodo e poi il pesce"
# from the kitchen's dinner and told stories to an empty bedroom for 3 minutes.
TELL_ON = re.compile(
    r"\b(prosegu\w*|(vai|va|andiamo|vada) avanti|continu[aiao]\w*|dimmi (di piu|altro|ancora)|"
    r"ancora (notizie|un po)|altre notizie|la prossima|^e poi$|"
    r"go on|carry on|keep going|continue|tell me more|next one|more news)\b"
)
# Yes in reply to "shall I go on?": keeps a telling going without starting one.
TELL_YES = re.compile(
    r"(si|certo|va bene|ok|okay|d'accordo|perfetto|bene|grazie|yes|yeah|sure|fine|thanks|"
    r"si grazie|ok grazie|yes please)"
)


_OTHER_SCRIPT = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_SPANISH = re.compile(
    r"\b(qué|cómo|dónde|cuándo|ustedes|usted|haces|estás|estoy|está|también|muy|hola|"
    r"tengo|puedes|quieres|eres|sobre|pero|nosotros|ahora|bueno)\b",
    re.IGNORECASE,
)


def foreign(text: str) -> bool:
    """Whether a transcription is in neither English nor Italian: another
    script, Spanish's opening ¿ or ¡, or two words only Spanish has."""
    text = text or ""
    return bool(_OTHER_SCRIPT.search(text) or re.search(r"[¿¡]", text) or len(_SPANISH.findall(text)) >= 2)


def _plain(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.lower())
    return " ".join(re.sub(r"[^\w' ]", " ", "".join(c for c in folded if not unicodedata.combining(c))).split())


def chunk_db(pcm: bytes) -> float:
    """How loud a stretch of 16-bit audio is, in dBFS (RMS)."""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)) if len(x) else -99.0


class EchoGate(FrameProcessor):
    """Stop the assistant hearing itself.

    This LineageOS build never registers `libaudiopreprocessing.so` in
    /vendor/etc/audio_effects.xml, so Android offers no echo canceller to any
    app and the browser is left with software AEC alone. With the speaker
    inches from the mic array that loses badly: measured 2026-10-05, the agent
    interrupted itself nine times in forty seconds and began answering its own
    replies.

    So input audio is dropped while the assistant is speaking, plus a short
    hangover for the room's reverb tail. The cost is that you cannot interrupt
    it by voice, which is why the kitchen page needs a visible stop button.
    """

    def __init__(self, hangover: float = HANGOVER) -> None:
        super().__init__()
        self._hangover = hangover
        self._speaking = False
        self._quiet_until = 0.0
        self._busy_until = 0.0
        self._dropped = 0
        self.started_at = 0.0
        # When audio last arrived from the display, muted or not. WebRTC keeps
        # sending silence while the page's mute is on, so a gap here means the
        # microphone itself has gone, not that somebody pressed a button.
        self.last_audio = 0.0

    @property
    def speaking(self) -> bool:
        """Whether the assistant has the floor, so nothing talks over it."""
        return self._speaking

    @property
    def busy(self) -> bool:
        """Whether a tool is running, holding the floor."""
        return time.monotonic() < self._busy_until

    def hold(self, seconds: float) -> None:
        """Keep the microphone shut while something slow is happening.

        Pipecat cancels a running function call the moment the user is heard
        to start speaking. In a kitchen that is a hair trigger: on 2026-10-05
        the camera was asked for, the assistant said it was looking, and a
        noise three seconds later killed the call. The work was already in a
        worker thread by then and could not be stopped, so the result arrived
        42 s afterwards, against a tool call id the model had long since
        abandoned, and collided with the reply to a different question.

        So the floor is held for the duration, the same way it is held while
        the assistant speaks. `seconds` bounds how long that can last.
        """
        self._busy_until = time.monotonic() + seconds

    def release(self) -> None:
        self._busy_until = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._speaking = True
            self.started_at = time.monotonic()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._speaking = False
            self._quiet_until = time.monotonic() + self._hangover

        if isinstance(frame, InputAudioRawFrame):
            now = time.monotonic()
            self.last_audio = now
            if self._speaking or now < self._quiet_until or now < self._busy_until:
                self._dropped += 1
                if self._dropped % 100 == 1:
                    logger.debug(f"echo gate: muted ({self._dropped} chunks)")
                return

        await self.push_frame(frame, direction)


class WakeArbiter:
    """One wake word, one answer, however many stations heard it."""

    def __init__(self, window: float = WAKE_ARBITRATION) -> None:
        self.window = window
        self._claims: dict[str, tuple[float, float, float | None, WakeGate]] = {}
        self._gates: set[WakeGate] = set()

    def join(self, gate: WakeGate) -> None:
        self._gates.add(gate)

    def leave(self, gate: WakeGate) -> None:
        self._gates.discard(gate)

    def claim(self, gate: WakeGate, clarity: float, voice: float | None = None) -> bool:
        """Whether this detection should wake its station. A later one at
        another station that is both clearer and louder (`voice`, dBFS) sends
        the earlier one back to sleep, and a faint one while another station
        is in a conversation is that conversation carrying (CROSS_CLARITY).

        Clarity alone favours the quietest room. On 2026-11-22 at 18:24
        Alex called twice from the kitchen and the bedroom S9 took both,
        49 dB to 47 and 43 to 41 above the room, while hearing him 7 and 5 dB
        quieter than the kitchen did: its room sits at -90 dBFS. Each of the
        five double hearings in the fortnight before went the same way."""
        # .words: a gate whose wake word never connected is awake for good.
        busy = [g.station for g in self._gates if g.station != gate.station and g.awake and g.words]
        if busy and clarity < CROSS_CLARITY:
            logger.info(
                f"wake word at {gate.station} ignored: {busy[0]} is in a conversation and it was "
                f"only {clarity:.0f} dB above the room here, so it is most likely that room carrying"
            )
            return False
        now = time.monotonic()
        rivals = [
            (place, heard, loud, other)
            for place, (at, heard, loud, other) in self._claims.items()
            if place != gate.station and now - at <= self.window
        ]
        self._claims[gate.station] = (now, clarity, voice, gate)
        if not rivals:
            return True
        best_place, best, best_voice, _ = max(rivals, key=lambda rival: rival[1])
        louder = voice is None or best_voice is None or voice > best_voice
        levels = (
            f" (voice {voice:.0f} dBFS there, {best_voice:.0f} at {best_place})"
            if voice is not None and best_voice is not None else ""
        )
        if clarity <= best or not louder:
            logger.info(
                f"wake word: {best_place} heard it first and {gate.station} not both clearer and louder "
                f"({clarity:.0f} dB above the room against {best:.0f}{levels}); {best_place} answers"
            )
            return False
        logger.info(
            f"wake word: heard more clearly at {gate.station} ({clarity:.0f} dB) than at "
            f"{best_place} ({best:.0f} dB){levels}; {gate.station} answers"
        )
        for _, _, _, other in rivals:
            other.yield_to(gate.station)
        return True


class KeepAliveFrame(InputAudioRawFrame):
    """The silence sent every KEEPALIVE seconds while asleep."""


class TurnStartedFrame(UserStartedSpeakingFrame):
    """Somebody started talking, by the local detector (LOCAL_TURNS)."""

    local = True


class TurnStoppedFrame(UserStoppedSpeakingFrame):
    """They stopped, by the local detector (LOCAL_TURNS)."""

    local = True


class WakeGate(FrameProcessor):
    """Keep the cloud model asleep until someone says the wake word.

    The display owns the microphone now, which it has to: Android 11 gives the
    mic to one app, and while kitchen-ear held it through scrcpy the browser
    got nothing but silence. That leaves this process as the only place the
    wake word can live.

    So every chunk of audio goes to openWakeWord locally — free, and it never
    leaves the house — while nothing reaches OpenAI until "alexa" is heard.
    Without this the session streams continuously to a metered API and answers
    whatever the kitchen happens to be saying; it struck up a conversation with
    the room twice during testing.
    """

    def __init__(
        self,
        on_state: Callable[[bool], None] | None = None,
        on_sleep: Callable[[], Awaitable[None]] | None = None,
        station: str = KITCHEN.id,
        arbiter: WakeArbiter | None = None,
        port: int = 0,
        on_words: Callable[[tuple[str, ...]], None] | None = None,
        takes: wake_takes.Recorder | None = None,
    ) -> None:
        super().__init__()
        self._on_state = on_state
        self._on_sleep = on_sleep
        self._on_words = on_words
        # Fed what the voice detector hears and when the wake word fires,
        # for recording the household saying it (wake_takes).
        self.takes = takes
        self.station = station
        self._own_port = self._port = port or WAKE_PORT
        # What this connection listens for, and the house's list it came from
        # (WAKE_RECHECK); they differ while a listed model is not installed.
        self.words: tuple[str, ...] = ()
        self._asked: tuple[str, ...] = ()
        self._tuning: dict = {}
        self._words_checked = 0.0
        self._rewiring: asyncio.Task | None = None
        # The service went away (a container restart), and with it every wake.
        self._lost = False
        self._arbiter = arbiter
        if arbiter:
            arbiter.join(self)
        self._awake = False
        self._awake_until = 0.0
        self._woke_at = float("-inf")
        # When the assistant last started or stopped speaking, for LISTEN_CAP.
        self._bot_at = float("-inf")
        # Microphone level per frame, for judging how clearly a wake word was
        # heard here compared with at another station.
        self._levels: deque[float] | None = None
        # While a reply is owed, the gate stays open regardless of the clock.
        self._answering_until = 0.0
        # Local voice detection, only while awake: see VOICE_HOLD.
        self._vad = None
        self._vad_buffer = b""
        self._voice_at = float("-inf")
        # Seconds of voice heard here this conversation. Logged at the end, so a
        # conversation the model never answered shows whether anyone spoke.
        self._voiced = 0.0
        # With none, the loudest sound and the surest the detector was, which
        # tell a silent room from a voice too quiet to count.
        self._loudest = -99.0
        self._surest = 0.0
        # The local turn (LOCAL_TURNS): the last TURN_WINDOW detector chunks,
        # voice or not, and whether a turn is open.
        self._recent: deque[bool] = deque(maxlen=TURN_WINDOW)
        # The level of each of those chunks that was voice (TURN_FLOOR).
        self._loud: deque[float] = deque(maxlen=TURN_WINDOW)
        self._too_faint = False
        self._in_turn = False
        self._turn_from = 0.0
        # This conversation: opened by the wake word rather than by the house,
        # whether anybody has started a turn, whether the assistant has spoken.
        self.by_word = False
        self.turn_ended_at = 0.0
        self._turned = False
        self.spoke = False
        self._overtime_logged = False
        self._kept_alive_at = float("-inf")
        self._tap: wave.Wave_write | None = None
        self._tap_checked = self._tap_since = float("-inf")
        self._tap_spent = False
        self._client: AsyncTcpClient | None = None
        self._reader: asyncio.Task | None = None
        # Shallow on purpose. This queue sits between the microphone and the
        # wake word only, so anything waiting in it is pure detection lag that
        # the rest of the pipeline does not share — and lag here is lost words
        # at the start of a question. The old ceiling of 200 frames allowed
        # nearly four seconds of it to build up unnoticed.
        self._outbox: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        self._sender: asyncio.Task | None = None
        self._resampler = SOXRStreamAudioResampler()
        self._started = False
        self._prime = False
        self._passed = 0
        # Both sized on the first frame, once the audio's shape is known.
        self._preroll: deque[InputAudioRawFrame] | None = None
        self._frame_seconds = 0.0

    # -- openWakeWord plumbing ------------------------------------------------

    async def _connect(self) -> None:
        self._client = AsyncTcpClient(WAKE_HOST, self._port)
        try:
            await self._client.connect()
        except OSError as err:
            if self._port == WAKE_PORT:
                raise
            logger.warning(
                f"wake word: nothing on port {self._port} for {self.station} ({err}); "
                f"using the shared service on {WAKE_PORT}"
            )
            self._port = WAKE_PORT
            self._client = AsyncTcpClient(WAKE_HOST, WAKE_PORT)
            await self._client.connect()
        asked = wake_words(self.station)
        installed = await self._installed()
        words = tuple(w for w in asked if installed is None or w in installed)
        if not words:
            # Asked only for names it lacks, the service quietly listens for
            # "okay nabu" instead: iris listed before its model is in.
            words = ("alexa",)
            logger.warning(
                f"wake word: {', '.join(asked)} not installed on port {self._port}; "
                f"listening for 'alexa' until it is"
            )
        # Read by our patched handler (wyoming-openwakeword/patched); an
        # unpatched one ignores them and keeps its command-line values.
        tuning = wake_tuning(self.station)
        detect = Detect(names=list(words)).event()
        detect.data.update(threshold=tuning["threshold"], trigger_level=tuning["frames"])
        await self._client.write_event(detect)
        await self._client.write_event(
            AudioStart(rate=WAKE_RATE, width=2, channels=1).event()
        )
        self.words = words
        self._asked = asked
        self._tuning = tuning
        self._lost = False
        self._sender = asyncio.create_task(self._send_loop())
        self._reader = asyncio.create_task(self._read_loop())
        logger.info(
            "wake word: listening for " + " or ".join(repr(w) for w in words)
            + ("" if self._port == WAKE_PORT else f" (port {self._port})")
            + f", threshold {tuning['threshold']:.2f} over {tuning['frames']} frame(s)"
        )

    async def _installed(self) -> set[str] | None:
        """The wake word models the service has, or None if it will not say."""
        try:
            await self._client.write_event(Describe().event())
            while True:
                event = await asyncio.wait_for(self._client.read_event(), WAKE_DESCRIBE_SECONDS)
                if event is None:
                    return None
                if Info.is_type(event.type):
                    return {m.name for w in Info.from_event(event).wake for m in w.models}
        except (asyncio.TimeoutError, OSError):
            return None

    async def _disconnect(self) -> None:
        for task in (self._sender, self._reader):
            if task:
                task.cancel()
        client, self._client = self._client, None
        if client:
            try:
                await client.write_event(AudioStop().event())
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass

    async def _rewire(self) -> None:
        """The house changed what it answers to, or the service went away
        (WAKE_RECHECK)."""
        before = self.words
        await self._disconnect()
        while not self._outbox.empty():
            self._outbox.get_nowait()
        self._port = self._own_port
        try:
            await self._connect()
        except Exception as err:  # noqa: BLE001
            # self.words is left as it was, so a later check tries again.
            self._client = None
            self._words_checked = time.monotonic() + 30 - WAKE_RECHECK
            logger.error(f"wake word: could not reconnect for {self.station}: {err}")
            return
        if self.words == before:
            logger.info(f"wake word at {self.station}: reconnected")
            return
        logger.info(f"wake word at {self.station}: {', '.join(before)} -> {', '.join(self.words)}")
        if self._on_words:
            self._on_words(self.words)

    def _recheck_words(self) -> None:
        now = time.monotonic()
        if now - self._words_checked < WAKE_RECHECK or (self._rewiring and not self._rewiring.done()):
            return
        self._words_checked = now
        if self._lost or wake_words(self.station) != self._asked or wake_tuning(self.station) != self._tuning:
            self._rewiring = asyncio.create_task(self._rewire())

    async def _send_loop(self) -> None:
        """Drain queued audio to openWakeWord."""
        while True:
            chunk = await self._outbox.get()
            try:
                await self._client.write_event(
                    AudioChunk(rate=WAKE_RATE, width=2, channels=1, audio=chunk).event()
                )
            except Exception as err:  # noqa: BLE001
                logger.warning(f"wake word: lost the connection while sending: {err}")
                self._lost = True
                return

    async def _read_loop(self) -> None:
        """Wake up when openWakeWord reports a detection."""
        while True:
            try:
                event = await self._client.read_event()
            except Exception as err:  # noqa: BLE001
                logger.warning(f"wake word: lost the connection while reading: {err}")
                self._lost = True
                return
            if event is None:
                logger.warning("wake word: service closed the connection")
                self._lost = True
                return
            if Detection.is_type(event.type):
                # The backlog is how far behind the wake word was running when
                # it spoke up, and so how much of the question's opening the
                # gate missed. It is the number to look at before reaching for
                # pre-roll again.
                behind = self._outbox.qsize() * self._frame_seconds
                clarity = self.clarity(behind)
                logger.info(
                    f"wake word heard at {self.station}: {Detection.from_event(event).name} "
                    f"({behind * 1000:.0f} ms behind, {clarity:.0f} dB above the room; {self.loudness(behind)})"
                )
                if not self._awake and clarity < WAKE_FLOOR:
                    logger.info(f"wake word ignored at {self.station}: under {WAKE_FLOOR:.0f} dB, the room rather than a voice")
                    continue
                if not self._awake and _restarting[0]:
                    logger.info(f"wake word ignored at {self.station}: restarting onto a new voice")
                    continue
                if self.takes:
                    self.takes.detected()
                if self._arbiter is None or self._arbiter.claim(self, clarity, self.voice_db(behind)):
                    if not self._awake:
                        self.by_word = True
                    self._wake()

    # -- state ----------------------------------------------------------------

    @property
    def awake(self) -> bool:
        """Whether a conversation is in progress, so nothing disruptive runs."""
        return self._awake

    @property
    def in_turn(self) -> bool:
        """Whether somebody is talking to her right now."""
        return self._awake and self._in_turn

    def _word_and_floor(self, behind: float = 0.0) -> tuple[float, float] | None:
        if not self._levels or not self._frame_seconds:
            return None
        levels = np.fromiter(self._levels, dtype=np.float32)
        recent = max(1, round((WAKE_SPAN + behind) / self._frame_seconds))
        if len(levels) <= recent:
            return None
        return float(np.percentile(levels[-recent:], 90)), float(np.percentile(levels[:-recent], 20))

    def clarity(self, behind: float = 0.0) -> float:
        """How far the wake word stood above this microphone's background, in
        dB: the loud end of the last second against the quiet end of before."""
        if not (both := self._word_and_floor(behind)):
            return 0.0
        word, floor = both
        return float(20 * np.log10((word + 1.0) / (floor + 1.0)))

    def voice_db(self, behind: float = 0.0) -> float | None:
        """The wake word's own level, in dB below full scale."""
        if not (both := self._word_and_floor(behind)):
            return None
        return float(20 * np.log10(max(both[0], 1.0) / 32768))

    def loudness(self, behind: float = 0.0) -> str:
        """The two levels behind clarity, in dB below full scale."""
        if not (both := self._word_and_floor(behind)):
            return "no levels yet"
        word, floor = (20 * np.log10(max(level, 1.0) / 32768) for level in both)
        return f"voice {word:.0f} dBFS, room {floor:.0f} dBFS"

    def yield_to(self, winner: str) -> None:
        """Another station heard the same wake word more clearly. Only a wake
        caused by that word is undone; a conversation already going stays."""
        if self._awake and time.monotonic() - self._woke_at <= WAKE_ARBITRATION:
            asyncio.create_task(self.sleep_now(f"{winner} heard the wake word more clearly"))

    def _wake(self) -> None:
        self._awake_until = time.monotonic() + AWAKE_SECONDS
        if not self._awake:
            self._awake = True
            self._woke_at = time.monotonic()
            self._prime = True
            self._passed = 0
            self._vad_buffer = b""
            self._voice_at = float("-inf")
            self._voiced = 0.0
            self._loudest = -99.0
            self._surest = 0.0
            self._recent.clear()
            self._loud.clear()
            self._too_faint = False
            self._in_turn = False
            self._turned = False
            self.spoke = False
            self._answering_until = 0.0
            self._overtime_logged = False
            if self._on_state:
                self._on_state(True)

    def wake(self, seconds: float = AWAKE_SECONDS) -> None:
        """Open the gate without the wake word, for a bounded window."""
        if not self._awake:
            self.by_word = False
        self._wake()
        self._awake_until = time.monotonic() + seconds

    def _touch(self) -> None:
        """Somebody is still talking, so the conversation is not over."""
        if self._awake:
            self._awake_until = time.monotonic() + AWAKE_SECONDS

    def heard_words(self) -> None:
        """The model transcribed something said to it."""
        self._touch()

    @property
    def spoken_to(self) -> bool:
        """Whether anybody has said anything since the gate opened. The
        tail of the wake word can be up to a few chunks of voice."""
        return self._turned or self._voiced >= 0.3

    async def _hear(self, frame: InputAudioRawFrame, direction: FrameDirection) -> None:
        """Note when a voice was last in the audio passing to the model, and
        with LOCAL_TURNS open and close the model's turns by it."""
        if self._vad is False or frame.sample_rate != 16000:
            return
        if self._vad is None:
            try:
                from pipecat.audio.vad.silero import SileroVADAnalyzer

                self._vad = SileroVADAnalyzer(sample_rate=16000)
                self._vad.set_sample_rate(16000)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"no local voice detector; the timeout may cut a sentence: {err}")
                self._vad = False
                return
        self._vad_buffer += frame.audio
        chunk = 512 * 2
        while len(self._vad_buffer) >= chunk:
            piece, self._vad_buffer = self._vad_buffer[:chunk], self._vad_buffer[chunk:]
            confidence = float(np.max(self._vad.voice_confidence(piece)))
            voiced = confidence >= VOICE_CONFIDENCE
            self._loudest = max(self._loudest, chunk_db(piece))
            self._surest = max(self._surest, confidence)
            if self.takes:
                self.takes.feed(piece, voiced)
            if voiced:
                self._voice_at = time.monotonic()
                self._voiced += 512 / 16000
            if LOCAL_TURNS:
                await self._follow_turn(voiced, direction, chunk_db(piece) if voiced else -99.0)

    async def _follow_turn(self, voiced: bool, direction: FrameDirection, loud: float = 0.0) -> None:
        self._recent.append(voiced)
        self._loud.append(loud if voiced else -99.0)
        now = time.monotonic()
        if self._in_turn:
            if now - self._voice_at >= TURN_END:
                await self._end_turn(direction)
        elif sum(self._recent) < TURN_START:
            self._too_faint = False
        elif max(self._loud) < TURN_FLOOR:
            if not self._too_faint:
                self._too_faint = True
                logger.info(
                    f"local turn: a voice too faint to be anybody talking "
                    f"({max(self._loud):.0f} dBFS at its loudest); not opening a turn"
                )
        else:
            self._in_turn, self._turn_from, self._turned = True, now, True
            self._too_faint = False
            logger.debug("local turn: somebody started talking")
            await self.push_frame(TurnStartedFrame(), direction)
        if voiced and self._in_turn and now - max(self._woke_at, self._bot_at) <= LISTEN_CAP:
            self._touch()

    async def _end_turn(self, direction: FrameDirection = FrameDirection.DOWNSTREAM, owed: bool = True) -> None:
        self._in_turn = False
        self.turn_ended_at = time.monotonic()
        logger.debug(f"local turn: over after {time.monotonic() - self._turn_from:.1f} s")
        await self.push_frame(TurnStoppedFrame(), direction)
        # Owed once per reply: a television talking in turns must not keep
        # pushing the deadline back.
        if owed and not self._answering_until:
            self._answering_until = time.monotonic() + ANSWER_GRACE

    def _mid_sentence(self, now: float) -> bool:
        """Whether closing now would cut somebody off, within OVERTIME."""
        deadline = max(self._awake_until, self._answering_until)
        if now - self._voice_at >= VOICE_HOLD or now - deadline >= OVERTIME:
            return False
        if not self._overtime_logged:
            self._overtime_logged = True
            logger.info("wake gate: a voice is still going at the timeout; waiting for it to stop")
        return True

    async def sleep_now(self, why: str) -> None:
        """End the conversation immediately, e.g. on a farewell."""
        self._answering_until = 0.0
        await self._sleep(why)

    async def _sleep(self, why: str = "nothing said for a while") -> None:
        if self._awake:
            self._awake = False
            if self._in_turn:
                await self._end_turn(owed=False)
            heard = f"; {self._voiced:.1f} s of voice here" if self._vad else ""
            if self._vad and self._voiced < 0.3:
                heard += f" (loudest {self._loudest:.0f} dBFS, voice confidence at most {self._surest:.2f})"
            logger.info(f"conversation over ({why}{heard}); waiting for the wake word")
            if self.takes and self.takes.active:
                asyncio.create_task(self.takes.finish("the conversation ended"))
            if self._on_state:
                self._on_state(False)
            # Whatever is half-spoken in the model's input buffer dies here.
            # Otherwise a sentence cut off by the gate closing stays queued and
            # gets answered on the next wake, arriving as a reply to something
            # said minutes ago.
            if self._on_sleep:
                try:
                    await self._on_sleep()
                except Exception as err:  # noqa: BLE001
                    logger.warning(f"could not clear the model's ear: {err}")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame) and not self._started:
            self._started = True
            try:
                await self._connect()
            except Exception as err:  # noqa: BLE001
                # Better to be always-on than mute: a broken wake word should
                # not make the kitchen unusable. It is noisy on purpose.
                logger.error(f"wake word unavailable, staying awake instead: {err}")
                self._wake()
                self._awake_until = float("inf")

        # Any speech, from either side, means the conversation is still alive.
        # The user's own speech counts because the model reports it upstream as
        # well as downstream; leaving it out was what let the gate shut in the
        # middle of an exchange.
        if isinstance(frame, (
            ProposedUserStartedSpeakingFrame,
            ProposedUserStoppedSpeakingFrame,
            BotStartedSpeakingFrame,
            BotStoppedSpeakingFrame,
        )):
            self._touch()

        if isinstance(frame, BotStartedSpeakingFrame):
            self.spoke = True
        if isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            self._bot_at = time.monotonic()

        # A question has been asked and its answer is owed.
        if isinstance(frame, ProposedUserStoppedSpeakingFrame):
            self._answering_until = time.monotonic() + ANSWER_GRACE
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._answering_until = 0.0

        if isinstance(frame, InputAudioRawFrame):
            if self._preroll is None:
                # Frame duration is only known once the first one arrives, so
                # the buffer is sized here rather than in __init__.
                self._frame_seconds = len(frame.audio) / 2 / frame.sample_rate
                kept = round(PREROLL_SECONDS / self._frame_seconds)
                # maxlen=0 makes every append a no-op, which is exactly what
                # "no pre-roll" should cost.
                self._preroll = deque(maxlen=kept)
                self._levels = deque(maxlen=round(LEVEL_HISTORY / self._frame_seconds))
                logger.info(
                    f"microphone: {frame.sample_rate} Hz, {frame.num_channels} ch, "
                    f"{len(frame.audio)} bytes per frame; "
                    + (f"keeping {kept} frames ({PREROLL_SECONDS:.1f} s) of pre-roll"
                       if kept else "no pre-roll")
                )
            samples = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32)
            self._levels.append(float(np.sqrt(np.mean(samples**2))) if len(samples) else 0.0)
            if not self._awake and self.words:
                self._recheck_words()
            await self._offer_to_wake_word(frame)
            if self._awake:
                await self._hear(frame, direction)
            now = time.monotonic()
            if (
                self._awake
                and now >= self._awake_until
                and now >= self._answering_until
                and not self._mid_sentence(now)
            ):
                await self._sleep()
            if not self._awake:
                self._preroll.append(frame)
                if KEEPALIVE and now - self._kept_alive_at >= KEEPALIVE:
                    self._kept_alive_at = now
                    silence = bytes(int(frame.sample_rate * 0.1) * 2 * frame.num_channels)
                    await self.push_frame(
                        KeepAliveFrame(audio=silence, sample_rate=frame.sample_rate, num_channels=frame.num_channels),
                        direction,
                    )
                return  # the model never hears this
            if self._prime:
                self._prime = False
                await self._flush_preroll()
            self._passed += 1
            if self._passed % 100 == 1:
                logger.debug(f"wake gate: passing audio to the model ({self._passed})")

        await self.push_frame(frame, direction)

    async def _flush_preroll(self) -> None:
        """Hand the model the audio from just before it woke up.

        Empty by default, and the reasoning is at PREROLL_SECONDS: openWakeWord
        speaks up while the wake word is still being said, so there is nothing
        to catch up on, and replaying the buffer fed the model its own wake
        word to answer.
        """
        buffered = list(self._preroll)
        if not buffered:
            return
        self._preroll.clear()
        for frame in buffered:
            await self.push_frame(frame, FrameDirection.DOWNSTREAM)
        logger.debug(f"wake gate: replayed {len(buffered)} frames from before the wake word")

    async def _offer_to_wake_word(self, frame: InputAudioRawFrame) -> None:
        if not self._client:
            return
        audio = frame.audio
        if frame.sample_rate != WAKE_RATE:
            audio = await self._resampler.resample(audio, frame.sample_rate, WAKE_RATE)
        self._record(audio)
        try:
            self._outbox.put_nowait(audio)
        except asyncio.QueueFull:
            # Dropping a chunk is far better than letting the wake word's
            # backlog add latency to the conversation itself.
            pass

    def _record(self, audio: bytes) -> None:
        """The measuring tap; see TAP_DIR."""
        now = time.monotonic()
        if now - self._tap_checked >= 1.0:
            self._tap_checked = now
            asked = (TAP_DIR / f"{self.station}.on").exists()
            if not asked:
                self._tap_spent = False
            if asked and not self._tap and not self._tap_spent:
                TAP_DIR.mkdir(exist_ok=True)
                path = TAP_DIR / f"{self.station}-{datetime.now():%H%M%S-%f}.wav"
                self._tap = wave.open(str(path), "wb")
                self._tap.setnchannels(1)
                self._tap.setsampwidth(2)
                self._tap.setframerate(WAKE_RATE)
                self._tap_since = now
                logger.warning(f"wake gate: recording what the wake word hears to {path.name}")
            elif self._tap and (not asked or now - self._tap_since >= TAP_SECONDS):
                self._tap.close()
                self._tap = None
                # Once per flag: a forgotten one must not record all day.
                self._tap_spent = asked
                logger.warning("wake gate: recording stopped")
        if self._tap:
            self._tap.writeframes(audio)

    async def cleanup(self) -> None:
        if self._tap:
            self._tap.close()
            self._tap = None
        if self._arbiter:
            self._arbiter.leave(self)
        if self._rewiring:
            self._rewiring.cancel()
        await self._disconnect()
        await super().cleanup()


# How long the kitchen camera must see nobody, with nothing said, before the
# person talking is taken to have walked off. Over 37 conversations to 12-04
# the count dropped to 0 31 times, mostly for a second or two while someone
# was still there; at 15 s it would have fired 8 times, 6 of them for good
# and 2 for somebody back within a minute.
AWAY_SECONDS = float(os.environ.get("KITCHEN_VOICE_AWAY", "15"))
WALKED_OFF = (
    "The person you were talking to walked out of the kitchen camera's view about "
    "{seconds} seconds ago and has said nothing since: you are most likely talking to "
    "an empty kitchen. If you were in the middle of something, stop there. Say one "
    "short line about it the way a person would who looks up and finds they have been "
    "left talking to themselves: light and dry, a little wry humour, in the language "
    "of the conversation, never a reproach. A single sentence, said once. Then nothing "
    "more. If they come back or "
    "speak, carry on from where you were."
)
CAME_BACK = (
    "The person who walked off is back in the kitchen camera's view. If they speak, "
    "you may welcome them back in a word before carrying on."
)


class Departure:
    """Notices the person Iris is talking to walking out of the camera's view.

    Armed only once the camera has seen somebody in this conversation: it
    cannot see the spot right in front of the display, so a conversation that
    starts with nobody in view may well have somebody standing at it. Reacts
    once per absence, and tells the model quietly when they come back.
    """

    def __init__(
        self,
        in_view: Callable[[], int | None],
        awake: Callable[[], bool],
        walked_off: Callable[[float], Awaitable[None]],
        came_back: Callable[[], Awaitable[None]],
        away: float = AWAY_SECONDS,
        poll: float = 1.0,
    ) -> None:
        self._in_view = in_view
        self._awake = awake
        self._walked_off = walked_off
        self._came_back = came_back
        self._away = away
        self._poll = poll
        self._seen = self._gone = False
        self._empty_since: float | None = None
        self._heard = 0.0

    def heard(self) -> None:
        """Somebody said something: whoever it is, the room is not empty."""
        self._heard = time.monotonic()
        self._empty_since = None

    async def run(self) -> None:
        was_awake = False
        while True:
            await asyncio.sleep(self._poll)
            try:
                await self.check(was_awake)
            except Exception as err:  # noqa: BLE001
                logger.debug(f"departure: {err!r}")
            was_awake = self._awake()

    async def check(self, was_awake: bool = True) -> None:
        if not self._awake():
            return
        if not was_awake:
            self._seen = self._gone = False
            self._empty_since = None
        count, now = self._in_view(), time.monotonic()
        if count is None:
            return
        if count >= 1:
            self._seen, self._empty_since = True, None
            if self._gone:
                self._gone = False
                logger.info("departure: they are back in view")
                await self._came_back()
            return
        if not self._seen or self._gone:
            return
        self._empty_since = self._empty_since or now
        if now - self._empty_since >= self._away and now - self._heard >= self._away:
            self._gone = True
            gone = now - self._empty_since
            logger.info(f"departure: nobody in view for {gone:.0f} s and nothing said; telling the model")
            await self._walked_off(gone)


class Teller(FrameProcessor):
    """Carries a telling on from one part to the next; see KEEP_TELLING.

    After the wake gate, where both sides of the floor pass: the assistant
    finishing (BotStoppedSpeakingFrame, upstream) and somebody starting to
    talk (the wake gate's local turns, downstream).     A part that ends with
    nobody speaking in the pause is followed by `go_on`; somebody speaking
    cancels it, and what they said is answered as usual.

    What they said also decides whether the telling goes on: asking to carry on turns it on, a
    plain yes leaves it as it is, and anything else turns it off.
    """

    def __init__(
        self,
        go_on: Callable[[bool], Awaitable[None]],
        present: Callable[[], bool] = lambda: True,
        free: Callable[[], bool] = lambda: True,
        pause: float | None = None,
    ) -> None:
        super().__init__()
        self._go_on = go_on
        self._present = present
        self._free = free
        self._pause = HANGOVER + TELL_PAUSE if pause is None else pause
        self.on = False
        self._unanswered = 0
        self._pending: asyncio.Task | None = None

    def start(self) -> None:
        if not self.on:
            logger.info("telling: on; each part carries on unless somebody speaks")
        self.on, self._unanswered = True, 0

    def stop(self, why: str) -> None:
        if self.on:
            logger.info(f"telling: off ({why})")
        self.on = False
        self._cancel()

    def heard(self) -> None:
        """Somebody said something: they are listening, and get the floor."""
        self._unanswered = 0
        self._cancel()

    def judge(self, utterance: str) -> None:
        """What they said, so far, as one utterance (see SignOff)."""
        said = _plain(utterance)
        if TELL_ON.search(said):
            self.start()
        elif said and not TELL_YES.fullmatch(said):
            self.stop("they said something else")

    def _cancel(self) -> None:
        if self._pending and not self._pending.done():
            self._pending.cancel()
        self._pending = None

    async def _after_part(self) -> None:
        await asyncio.sleep(self._pause)
        self._pending = None
        if not self.on or not self._free():
            return
        self._unanswered += 1
        if self._unanswered >= TELL_UNSEEN and not self._present():
            self.stop("nobody seen or heard in the kitchen for a while")
            return
        last = self._unanswered >= TELL_UNANSWERED
        if last:
            self.stop(f"{self._unanswered} parts with no word from anybody")
        await self._go_on(last)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStoppedSpeakingFrame) and self.on:
            self._cancel()
            self._pending = asyncio.create_task(self._after_part())
        elif isinstance(frame, (BotStartedSpeakingFrame, UserStartedSpeakingFrame)):
            if isinstance(frame, UserStartedSpeakingFrame):
                self._unanswered = 0
            self._cancel()
        await self.push_frame(frame, direction)

    async def cleanup(self) -> None:
        self._cancel()
        await super().cleanup()


def hold_on_due(gate: "EchoGate", wake_gate: "WakeGate") -> bool:
    """A tool is still running, she is not talking, the conversation is on,
    and she has said nothing since the question ended (her own 'fammi
    controllare' counts)."""
    return (
        gate.busy and not gate.speaking and wake_gate.awake
        and gate.started_at <= wake_gate.turn_ended_at
    )


class Cue(FrameProcessor):
    """Plays a recorded line (cues.py) straight to the speaker, just before
    the transport, so the echo gate sees the assistant speaking as usual."""

    async def play(self, pcm: bytes) -> None:
        step = cues.RATE * 2 // 25  # 40 ms
        for i in range(0, len(pcm), step):
            await self.push_frame(OutputAudioRawFrame(audio=pcm[i:i + step], sample_rate=cues.RATE, num_channels=1))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class BotWords(FrameProcessor):
    """Hands each reply's words, whole, to `on_reply`. Right after the model,
    where its transcription of itself passes on the way out."""

    def __init__(self, on_reply: Callable[[str], None]) -> None:
        super().__init__()
        self._on_reply = on_reply
        self._words: list[str] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSTextFrame):
            self._words.append(frame.text if frame.includes_inter_frame_spaces else f"{frame.text} ")
        elif isinstance(frame, (LLMFullResponseEndFrame, BotStoppedSpeakingFrame, InterruptionFrame)):
            if self._words:
                said, self._words = "".join(self._words), []
                self._on_reply(said)
        await self.push_frame(frame, direction)


class SignOff(FrameProcessor):
    """The fallback for ending a conversation, behind the model's own judgement.

    `END_CONVERSATION` is the primary route and this is the safety net, which
    is the opposite of how it started out. The two fail for unrelated reasons —
    the phrase list cannot cope with novel wording or a mangled transcript, the
    model occasionally just does not reach for the tool — so running both
    covers more than either does alone.

    Acting is therefore deferred. If the model calls the tool, the gate is shut
    before the delay is up and this does nothing, leaving the "Bye." it was
    halfway through saying to finish. Only when the model lets a farewell pass
    does this step in, cancel the reply and close the gate — which is abrupt,
    and meant to be: that case is the one where it was about to ask what else
    you needed.

    **Placement is the whole trick, and it took two goes.** The realtime
    service pushes `TranscriptionFrame` UPSTREAM, back towards the microphone,
    not downstream with the reply — so sitting after the model sees nothing.
    But moving it up the pipeline is not enough either, because the user
    context aggregator *consumes* the frame ("consumed here and not pushed
    downstream, same as final TranscriptionFrame") rather than passing it on.
    It is a dead end in both directions.

    So this has to sit in the one gap between the model and the aggregator:
    immediately before `llm` in the pipeline order, which makes it the model's
    upstream neighbour and the first thing to see a transcription.
    """

    def __init__(
        self,
        on_sign_off: Callable[[str], Awaitable[None]],
        still_open: Callable[[], bool],
        cancel_reply: Callable[[], Awaitable[None]],
        on_noise: Callable[[], Awaitable[None]],
        on_blank: Callable[[], None] | None = None,
        on_words: Callable[[], None] | None = None,
        on_utterance: Callable[[str], None] | None = None,
        on_piece: Callable[[str], None] | None = None,
        faint: Callable[[], bool] | None = None,
        on_faint: Callable[[str], None] | None = None,
        judge: Callable[[str, str], Awaitable[bool]] | None = None,
        last_reply: Callable[[], str] | None = None,
        close_after_reply: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        """`faint` says whether the turn just heard was too faint to be
        anybody talking (VoiceTap.faint); `on_faint` still gets its words.

        `judge(said, last_reply())` asks whether a short utterance the phrase
        list did not take is a goodbye (goodbye_meant). One it says yes to is
        handed to `close_after_reply` (Closer.close), so her goodbye is
        not cut off and a question she ends on is listened for; without it,
        to `on_sign_off`."""
        super().__init__()
        self._faint = faint
        self._on_faint = on_faint
        self._judge = judge
        self._last_reply = last_reply
        self._close_after_reply = close_after_reply
        self._on_sign_off = on_sign_off
        self._still_open = still_open
        self._cancel_reply = cancel_reply
        self._on_noise = on_noise
        self._on_blank = on_blank
        self._on_words = on_words
        self._on_utterance = on_utterance
        self._on_piece = on_piece
        self._seen = 0
        self._empty = 0
        self._blank_run = 0
        self._pending: asyncio.Task | None = None
        self._asking: asyncio.Task | None = None
        self._utterance = ""
        self._last_heard = 0.0
        self._faint_at = float("-inf")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            self._seen += 1
            if self._seen == 1:
                # Says nothing about what was said, only that this processor is
                # on the path the frames actually travel. Its absence is what
                # the first version was missing.
                logger.info("sign-off watcher is receiving transcriptions")
            if LOG_TRANSCRIPT:
                # Off by default: this writes what was said in the kitchen to
                # the journal, and so to disk.
                logger.debug(f"heard: {frame.text!r} (sign-off: {is_sign_off(frame.text)})")

            if not frame.text.strip():
                # Nothing was transcribed, so nothing was said — whatever the
                # microphone picked up, it held no words.
                #
                # Measured 2026-10-09: woken falsely at 00:44, the transcriber
                # returned six empty strings in a row and the model answered
                # anyway, talking for nine seconds to an empty kitchen. That is
                # the "she replied to something I never said" report. The model
                # is given audio, finds no speech in it, and rather than stay
                # quiet invents a turn to respond to.
                #
                # Interim results arrive as InterimTranscriptionFrame, which is
                # a sibling class and not caught here, so this only ever fires
                # on a final transcription that genuinely came back blank.
                #
                # The frame is swallowed as well as interrupted, so the context
                # aggregator never records an empty user turn.
                self._empty += 1
                logger.info(
                    f"nothing transcribed ({self._empty} so far) — "
                    "interrupting rather than answering silence"
                )
                await self._cancel_reply()
                await self.broadcast_interruption()
                if self._on_blank:
                    try:
                        self._on_blank()
                    except Exception as err:  # noqa: BLE001
                        logger.warning(f"could not keep the blank turn: {err}")

                # Cancelling one reply is not enough on its own. Every blank
                # turn still counts as somebody talking and keeps the gate
                # open, so music holds her awake for as long as it plays —
                # measured 2026-10-12: woken by music at 11:47:36, three blank
                # turns, still listening 45 s later when Stop was pressed.
                await self._noise()
                return

            if (faint := self._faint and self._faint()) or foreign(frame.text):
                # Words made up from near-silence (speaker.FAINT_TURN): they
                # neither end the conversation nor become a line, and the
                # reply to them is cut, like a blank turn's. A cry for help
                # from the far end of the house is faint too, so the distress
                # net still hears them.
                #
                # So are words in neither household language. The prompt says
                # a third language is a mishearing, and the model answers it in
                # that language anyway: "¿Qué opinas ustedes sobre…" in the
                # kitchen on 11-17, and on 11-26 at 20:17 the S9 overhearing
                # the kitchen's dinner as "¿Qué haces?" and replying in Spanish.
                logger.info(
                    "words from a turn too faint to be anybody talking; not taken as said" if faint
                    else "words in neither household language: misheard, not taken as said"
                )
                if self._on_faint:
                    self._on_faint(frame.text.strip())
                await self._cancel_reply()
                await self.broadcast_interruption()
                # Once a turn, however many pieces it is transcribed in.
                now = time.monotonic()
                if now - self._faint_at > FRAGMENT_GAP:
                    await self._noise()
                self._faint_at = now
                return

            self._blank_run = 0
            # Gemini sends no user-speaking frames, so words are the only sign
            # from it that somebody is still talking to her.
            if self._on_words:
                self._on_words()
            if self._on_piece:
                self._on_piece(frame.text)
            # Gemini transcribes a turn in pieces, so "set a timer for the
            # sauce, thanks" arrives as two frames, and the second one alone
            # is a farewell: the backstop closed the conversation before the
            # timer was set. Judged as one utterance, it is a request.
            now = time.monotonic()
            piece = now - self._last_heard <= FRAGMENT_GAP
            self._last_heard = now
            self._utterance = f"{self._utterance if piece else ''} {frame.text.strip()}".strip()
            if self._on_utterance:
                self._on_utterance(self._utterance)
            # Whatever the judge was asked about has been superseded.
            if self._asking:
                self._asking.cancel()
                self._asking = None
            if is_sign_off(self._utterance):
                if not self._pending:
                    self._pending = asyncio.create_task(self._close_unless_handled(self._utterance))
            else:
                if self._pending and piece:
                    self._pending.cancel()
                    self._pending = None
                if self._judge and not self._pending and len(self._utterance.split()) <= GOODBYE_WORDS:
                    self._asking = asyncio.create_task(self._close_if_meant(self._utterance))

        await self.push_frame(frame, direction)

    async def _noise(self) -> None:
        self._blank_run += 1
        if self._blank_run >= BLANK_TURNS and self._still_open():
            self._blank_run = 0
            await self._on_noise()

    async def _close_unless_handled(self, text: str) -> None:
        """Give the model its chance, then end the conversation if it did not."""
        try:
            await asyncio.sleep(BACKSTOP_DELAY)
            if not self._still_open():
                logger.info(f"sign-off {text!r} — the model handled it")
                return
            logger.info(f"sign-off {text!r} — the model did not, closing")
            await self._cancel_reply()
            await self.broadcast_interruption()
            await self._on_sign_off(text)
        except asyncio.CancelledError:
            pass
        finally:
            if self._pending is asyncio.current_task():
                self._pending = None

    async def _close_if_meant(self, text: str) -> None:
        """Ask the judge; on a goodbye the model did not close, close after
        her reply, unless somebody spoke again meanwhile."""
        heard_at = self._last_heard
        try:
            before = self._last_reply() if self._last_reply else ""
            meant, _ = await asyncio.gather(self._judge(text, before), asyncio.sleep(BACKSTOP_DELAY))
            if not meant:
                return
            if not self._still_open():
                logger.info(f"goodbye {text!r} — the model handled it")
                return
            if self._last_heard != heard_at:
                return
            logger.info(f"goodbye {text!r} understood; the model did not close, closing after her reply")
            if self._close_after_reply:
                await self._close_after_reply(f"told {text!r}")
            else:
                await self._on_sign_off(text)
        except asyncio.CancelledError:
            pass
        finally:
            if self._asking is asyncio.current_task():
                self._asking = None

    async def cleanup(self) -> None:
        if self._asking:
            self._asking.cancel()
        if self._pending:
            self._pending.cancel()
        await super().cleanup()


# Watchdogs. On 2026-10-16 at 19:03 the model's websocket died without a
# close frame; every audio frame after it failed with "Error sending client
# event" — some 1,250 of them — and the kitchen was deaf until the hourly
# renewal happened to rebuild the session. These rebuild it within seconds.
ERROR_BURST = int(os.environ.get("KITCHEN_VOICE_ERROR_BURST", "5"))
ERROR_WINDOW = 30.0
MIC_SILENCE = float(os.environ.get("KITCHEN_VOICE_MIC_SILENCE", "30"))
HEALTH_SECONDS = 10.0
DISPLAY_WATCH = os.environ.get("KITCHEN_DISPLAY_WATCH", "1") == "1"
QUOTA_ALERT_EVERY = 6 * 3600.0

# When the provider last refused for want of credit. Pipecat logs the
# exception that kills Gemini's connection task and then swallows it, so the
# log line is the only trace the refusal leaves.
_credit_refused = [0.0]
logger.add(
    lambda _message: _credit_refused.__setitem__(0, time.monotonic()),
    level="ERROR",
    format="{message}",
    filter=lambda record: "credits are depleted" in record["message"],
)


class House:
    """The parts that outlive a display session.

    Presence, the device registry, the situation watch and the voiceprints
    used to be built per session, so every hourly renewal or page reload
    threw away who had been seen and stopped the camera watch. The safety
    watch in particular has to keep running while the display is gone — that
    is when nobody else would notice anything.
    """

    def __init__(self) -> None:
        self.presence = KitchenPresence()
        self.registry = devices.Registry()
        self.situation = Situation(self.presence, self.registry)
        self.prints = voiceprints()
        self.wake = WakeArbiter()
        self.presence.start()
        self.situation.start()
        # Stations marked `watch` are expected to be online from the start;
        # the rest are watched from their first connection, so a device that
        # has not been set up yet does not page anybody.
        for place in all_stations().values():
            if place.watch:
                self.display(place, start=True)
        self._credit_alerted = -QUOTA_ALERT_EVERY
        asyncio.create_task(self._warm())

    async def out_of_credit(self) -> None:
        """Tell Alex the assistant has gone quiet, once per outage-ish:
        every station hits this at once and keeps hitting it on each retry."""
        now = time.monotonic()
        if now - self._credit_alerted < QUOTA_ALERT_EVERY:
            return
        self._credit_alerted = now
        provider, billing = (
            ("Gemini", "https://ai.studio/projects")
            if MODEL == "gemini"
            else ("OpenAI", "https://platform.openai.com/settings/organization/billing/")
        )
        await outbox.tell_owner(
            f"The voice assistant is out of {provider} credit, so it cannot answer anyone in the "
            f"kitchen or the bedroom. Add credit at {billing} "
            "and it works again from the next thing anyone says."
        )

    def display(self, place: Station, start: bool = False):
        watch = display_watch(place)
        # Off only for a second, test instance of the server, which must not
        # go reloading the real displays it is not connected to.
        if start and DISPLAY_WATCH and not watch.watching:
            watch.start()
        return watch

    async def _warm(self) -> None:
        """Load the voice model and the device list before anyone needs them."""
        try:
            await asyncio.to_thread(self.prints.load)
            from speaker import MODEL as VOICE_MODEL

            if VOICE_MODEL.exists():
                await asyncio.to_thread(self.prints._ensure_model)
            await self.registry.refresh()
            gear = await self.registry.devices()
            from situation import SCENE_SECONDS

            profiles = self.prints.load()
            logger.info(
                f"house: {len(gear)} controllable devices; voice profiles: "
                + (", ".join(f"{k} ({len(v)})" for k, v in profiles.items()) or "none yet")
                + "; camera look "
                + (f"every {SCENE_SECONDS:.0f}s while someone is in view" if SCENE_SECONDS > 0 else "off")
                + f"; display watch {'on' if DISPLAY_WATCH else 'off'}"
                + "; stations: " + ", ".join(all_stations())
            )
        except Exception as err:  # noqa: BLE001
            logger.warning(f"could not warm up: {err}")


_house: House | None = None


def house() -> House:
    global _house
    if _house is None:
        _house = House()
    return _house


def build_llm(station: Station = KITCHEN):
    """Return the realtime service. Swapping providers happens only here."""
    if MODEL == "gemini":
        from pipecat.services.google.gemini_live.llm import (
            ContextWindowCompressionParams,
            GeminiLiveLLMService,
        )

        class GeminiLive(GeminiLiveLLMService):
            """Moves to a fresh connection when Gemini gives notice, about every
            nine minutes, instead of waiting to be cut off fifty seconds later.

            Pipecat ignores the notice. The cut-off then counts as a failure,
            and the count is only forgiven when the server next says something,
            which on a quiet line it may not: every third one would tear down
            the whole session and reconnect the display.
            """

            _dropping_until = 0.0

            def drop_reply(self, drop: bool = True) -> None:
                """Throw away the rest of the reply being generated.

                Gemini Live has no `response.cancel`, and pipecat's interruption
                only clears the audio already queued: whatever arrives after it
                plays. On 2026-11-17 at 15:54 a faint turn was judged not said
                and interrupted 0.1 s before the reply's first audio, and all
                ten seconds of it played after she had gone to sleep. The model
                still finishes the turn, so the drop holds until its
                turn_complete, the next turn, or DROP_REPLY_MAX.
                """
                self._dropping_until = time.monotonic() + DROP_REPLY_MAX if drop else 0.0
                if drop:
                    logger.info("gemini: dropping the rest of this reply")

            def _dropping(self) -> bool:
                return time.monotonic() < self._dropping_until

            async def _handle_msg_model_turn(self, msg):
                if not self._dropping():
                    await super()._handle_msg_model_turn(msg)

            async def _handle_msg_output_transcription(self, message):
                if not self._dropping():
                    await super()._handle_msg_output_transcription(message)

            async def _handle_msg_turn_complete(self, message):
                self._dropping_until = 0.0
                await super()._handle_msg_turn_complete(message)

            async def _handle_user_started_speaking(self, frame):
                self._dropping_until = 0.0
                await super()._handle_user_started_speaking(frame)

            async def _handle_server_message(self, message):
                await super()._handle_server_message(message)
                if message.go_away and not self._disconnecting:
                    left = float((message.go_away.time_left or "0s").rstrip("s") or 0)
                    self.create_task(self._move_on(left), "gemini_go_away")

            async def _move_on(self, left: float) -> None:
                # Not over a reply: the resumed session keeps the conversation,
                # but the audio in flight would be cut.
                deadline = time.monotonic() + max(0.0, left - 5.0)
                while self._bot_is_responding and time.monotonic() < deadline:
                    await asyncio.sleep(0.5)
                logger.info("gemini: the server is retiring this connection; moving to a fresh one")
                self._consecutive_failures = 0
                await self._reconnect()

            async def _disconnect(self):
                # Pipecat forgets which tool results it has sent when it
                # disconnects, so the first tool to finish after a reconnect
                # sent every result of the session again, and the model
                # answered each: on 2026-10-25 at 15:00 one look_here came back
                # with seven stale results (an old photo, two end_conversations,
                # house rules), and Iris talked five times over and hung up
                # twice. The resumed session already has them.
                sent, names = set(self._completed_tool_calls), dict(self._tool_call_id_to_name)
                await super()._disconnect()
                self._completed_tool_calls |= sent
                self._tool_call_id_to_name = {**names, **self._tool_call_id_to_name}

            async def _connection_task_handler(self, config):
                # Left to guess, the transcriber hears a quiet "che ore sono"
                # from across the kitchen as Korean or Spanish, and the model
                # takes the misheard words for what was said. Naming the
                # household's two languages fixed it in replays of a walk test.
                config.input_audio_transcription = AudioTranscriptionConfig(language_codes=LANGUAGES)
                await super()._connection_task_handler(config)

            async def _handle_user_stopped_speaking(self, frame):
                if self._vad_disabled and self._user_is_speaking and self._session and self._ready_for_realtime_input:
                    try:
                        await self._session.send_realtime_input(text=turn_clock())
                    except Exception as e:  # noqa: BLE001
                        await self._handle_send_error(e)
                await super()._handle_user_stopped_speaking(frame)

            async def _send_user_audio(self, frame):
                # Outside a turn pipecat only buffers audio, and the
                # keepalive has to reach the server to count.
                if not (isinstance(frame, KeepAliveFrame) and self._vad_disabled and not self._user_is_speaking):
                    await super()._send_user_audio(frame)
                    return
                if self._session and self._ready_for_realtime_input and not self._disconnecting:
                    try:
                        await self._session.send_realtime_input(
                            audio=Blob(data=frame.audio, mime_type=f"audio/pcm;rate={frame.sample_rate}")
                        )
                    except Exception as e:  # noqa: BLE001
                        await self._handle_send_error(e)

        from google.genai.types import AudioTranscriptionConfig, Blob
        from pipecat.services.google.gemini_live.llm import GeminiVADParams

        LANGUAGES = ["it-IT", "en-US"] if station.language == "it" else ["en-US", "it-IT"]

        # Without compression Gemini ends an audio session after about fifteen
        # minutes, well short of the renewal below.
        # The live prompt, standing rules and all: Gemini never applies a
        # change of instructions to an open session (see `prompt_watch`), and
        # with the plain prompt here the rules set on 10-25 never reached it.
        return GeminiLive(
            api_key=secret("GOOGLE_API_KEY"),
            system_instruction=live_prompt(station),
            settings=GeminiLiveLLMService.Settings(
                context_window_compression=ContextWindowCompressionParams(enabled=True),
                voice=GEMINI_VOICE,
                model=GEMINI_MODEL,
                vad=GeminiVADParams(disabled=True) if LOCAL_TURNS else None,
            ),
            user_audio_preroll_secs=TURN_PREROLL,
        )

    from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
    from pipecat.services.openai.realtime.events import (
        AudioConfiguration,
        AudioInput,
        InputAudioNoiseReduction,
        InputAudioTranscription,
        SemanticTurnDetection,
        SessionProperties,
    )

    # These all live under audio.input, not at the top level. SessionProperties
    # is a plain pydantic model that drops unknown keys without complaining, so
    # passing turn_detection= directly looks like it works and silently does
    # nothing — which is how the first week of measurements ran on OpenAI's
    # default VAD rather than semantic turn detection.
    # Deliberately close to OpenAI's defaults.
    #
    # These fields had been silently discarded for the first week (they belong
    # under audio.input, and SessionProperties drops unknown keys without
    # complaining). Switching them all on at once made comprehension noticeably
    # worse, so they are back off until each can be tried on its own:
    #
    #   KITCHEN_VOICE_TURN=semantic  — end turns on meaning instead of silence.
    #     Risks cutting a sentence off early when it misjudges.
    #   KITCHEN_VOICE_NOISE=far_field|near_field — aggressive enough on a
    #     close signal to take intelligibility with the noise.
    #
    # Input transcription stays on: it only decides whether the model reports
    # what it heard, which the display's transcript needs, and it does not
    # touch how the audio is understood.
    audio_in = AudioInput(transcription=InputAudioTranscription())

    if os.environ.get("KITCHEN_VOICE_TURN") == "semantic":
        audio_in.turn_detection = SemanticTurnDetection()
    noise = os.environ.get("KITCHEN_VOICE_NOISE")
    if noise:
        audio_in.noise_reduction = InputAudioNoiseReduction(type=noise)

    session = SessionProperties(
        instructions=live_prompt(station),
        audio=AudioConfiguration(input=audio_in),
    )

    return OpenAIRealtimeLLMService(
        api_key=secret("OPENAI_API_KEY"),
        settings=OpenAIRealtimeLLMService.Settings(session_properties=session),
    )


def adopt_context(llm, context: LLMContext) -> None:
    """Give the realtime service its context before it connects.

    Pipecat sends the tools to OpenAI in the session update, and builds that
    from the context only once it has one. It expects the first context frame
    as a kick-off — a greeting at connect — and nothing here ever sends one,
    so the first frame came from the aggregator after the first question,
    when the server had already started answering it. Measured 2026-10-17:
    "what's the temperature in Alex's bedroom" on a fresh session got
    "I can't reach the house sensors" with no tool called, because there were
    none yet; then Pipecat replayed the question as text and asked for a
    second response, which the server refused. Every session renewal, hourly,
    started that way.

    Adopted here, the opening session update carries the tools, and the
    first context frame is treated as the update it is.
    """
    if hasattr(llm, "_llm_needs_conversation_setup") and getattr(llm, "_context", None) is None:
        llm._context = context
        llm._llm_needs_conversation_setup = False
    # Gemini Live is stricter: it streams no microphone audio at all until it
    # has a context, so without this it heard nothing and never answered.
    # Adopted before it connects, the context supplies the tools, and an
    # empty one opens the audio on connect without prompting a reply.
    elif hasattr(llm, "_ready_for_realtime_input") and getattr(llm, "_context", None) is None:
        llm._context = context


# Switching voice. The voice is baked into the session, so a new one chosen in
# the portal (house.gemini_voice) needs a restart, and a restart drops any
# conversation and every timer (they live only in this process). So it waits
# until no station has either, nor is speaking, for VOICE_QUIET seconds — a
# conversation just ended may be followed at once by another wake word — then
# takes SIGTERM like a manual restart; systemd starts it again and the
# displays reconnect by themselves.
VOICE_LOOK = 2.0
VOICE_QUIET = float(os.environ.get("KITCHEN_VOICE_SWITCH_QUIET", "20"))
# Each live session's answer to "what would a restart interrupt here?".
_sessions: dict[object, Callable[[], str | None]] = {}
_restarting = [False]
_voice_watch: list[asyncio.Task | None] = [None]


def _busy() -> str | None:
    for check in list(_sessions.values()):
        if why := check():
            return why
    return None


def _voice_state(state: dict) -> None:
    try:
        VOICE_SWITCH.write_text(json.dumps({"live": GEMINI_VOICE, **state}) + "\n")
    except OSError as err:
        logger.warning(f"voice: could not write {VOICE_SWITCH.name}: {err}")


async def watch_voice_choice() -> None:
    shown: dict | None = None
    quiet_since: float | None = None
    # Her "un attimo" lines in the new voice, recorded while the switch waits
    # for quiet so they are there from the first conversation after it.
    recording: dict[str, asyncio.Task] = {}
    while True:
        chosen = gemini_voice()
        if MODEL == "gemini" and chosen != GEMINI_VOICE and chosen not in recording:
            logger.info(f"voice: recording the hold-on lines in {chosen}")
            recording[chosen] = asyncio.create_task(asyncio.to_thread(cues.ensure, chosen))
        why = _busy() if chosen != GEMINI_VOICE and MODEL == "gemini" else None
        if chosen == GEMINI_VOICE or MODEL != "gemini":
            state, quiet_since = {"chosen": chosen, "waiting_for": None}, None
        elif why:
            state, quiet_since = {"chosen": chosen, "waiting_for": why}, None
        else:
            quiet_since = quiet_since or time.monotonic()
            state = {"chosen": chosen, "waiting_for": f"{VOICE_QUIET:.0f} s of quiet everywhere"}
        if state != shown:
            if state["waiting_for"]:
                logger.info(f"voice: {chosen} chosen; restarting onto it after {state['waiting_for']}")
            _voice_state(state)
            shown = state
        if quiet_since and time.monotonic() - quiet_since >= VOICE_QUIET:
            # No new wake from here on; one already on its way gets half a
            # second to show, and wins.
            _restarting[0] = True
            await asyncio.sleep(0.5)
            if why := _busy():
                _restarting[0] = False
                quiet_since = None
                continue
            if (lines := recording.get(chosen)) and not lines.done():
                try:
                    await asyncio.wait_for(asyncio.shield(lines), 30)
                except Exception as err:  # noqa: BLE001
                    logger.warning(f"voice: hold-on lines in {chosen} not ready ({err!r}); restarting anyway")
            logger.info(f"voice: restarting onto {chosen} (was {GEMINI_VOICE}); every station is quiet")
            _voice_state({"chosen": chosen, "waiting_for": "restarting now"})
            os.kill(os.getpid(), signal.SIGTERM)
            return
        await asyncio.sleep(VOICE_LOOK)


async def bot(runner_args: RunnerArguments) -> None:
    """Entry point the Pipecat runner looks for."""
    if _voice_watch[0] is None:
        _voice_watch[0] = asyncio.create_task(watch_voice_choice())
    transport = await create_transport(
        runner_args,
        {
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
        },
    )

    # Which device this session is on. server.py has already refused any
    # station it does not know, so the fallback is only for the Playground.
    body = getattr(runner_args, "body", None) or {}
    station = find_station(body.get("station") if isinstance(body, dict) else None) or KITCHEN
    light = station.light or (LIGHT_ENTITY if station.id == KITCHEN.id else "")

    llm = build_llm(station)
    # What the session's instructions hold, so a rule set since is sent at the next wake.
    applied_prompt = [live_prompt(station)]

    async def cancel_reply() -> None:
        """Tell the model to stop generating the reply it is part-way through.

        An interruption alone is not enough. Pipecat sends `response.cancel`
        only when turn detection is local; with server-side turn detection it
        assumes the server cancelled already, which is true only when the
        interruption was the user speaking. Stop, a blank transcription and the
        sign-off backstop are not speech, so the reply kept streaming and each
        new chunk restarted playback — measured 2026-10-09, twelve presses of
        Stop in thirteen seconds, each followed by her resuming within 300 ms.

        A cancel with nothing in progress comes back as
        `response_cancel_not_active`, which the service logs and ignores.
        Gemini has no cancel, so its reply is dropped as it arrives.
        """
        from pipecat.services.openai.realtime import events

        if hasattr(llm, "drop_reply"):
            llm.drop_reply()
        elif hasattr(llm, "send_client_event"):
            await llm.send_client_event(events.ResponseCancelEvent())

    connection = getattr(runner_args, "webrtc_connection", None)

    def notify(**data) -> None:
        """Send the display a message. Shaped like RTVI so the page has one
        inbound format to parse."""
        if connection:
            connection.send_app_message(
                {"label": "rtvi-ai", "type": "server-message", "data": data}
            )

    async def speak(
        instruction: str, listen: float | None = None, remember: str | None = None
    ) -> None:
        """Make the assistant say something nobody asked for.

        The obvious route — appending a message and re-running the model — does
        not work here: Pipecat's realtime service leaves `LLMMessagesAppendFrame`
        unimplemented, and a system message is stripped out of the context into
        the session instructions anyway. The first attempt therefore produced a
        response with no new content at all, and the model filled the silence
        with a generic greeting instead of announcing the timer.

        So the instruction rides on the response itself, which is what the
        Realtime API's per-response `instructions` field is for. The audio
        comes back through the normal receive path, so the echo gate still
        sees the assistant speaking and still deafens the microphone for it.

        `wake_gate` and `task` are bound late on purpose: neither exists until
        the pipeline does.
        """
        from pipecat.services.openai.realtime import events

        if MODEL != "gemini" and not hasattr(llm, "send_client_event"):
            logger.warning(f"{MODEL} cannot speak unprompted; skipping: {instruction}")
            return

        # Two responses at once is an error, and a timer that lands mid-sentence
        # should queue rather than collide.
        for _ in range(40):
            if not gate.speaking:
                break
            await asyncio.sleep(0.25)

        # Deliberately one-way by default. Opening the microphone after an
        # announcement sounds friendly, and the first time a timer went off it
        # left the gate open for 25 s — during which the agent transcribed a
        # video playing in the kitchen and started answering it. Chatting with
        # the television is the exact failure the wake word exists to prevent,
        # so a reply costs one "alexa".
        #
        # `listen` overrides that for the announcements that are questions. A
        # medication reminder is useless if "yes, I took it" cannot land, so
        # the caller asks for a window and keeps it short.
        if window := (listen if listen is not None else REPLY_WINDOW):
            wake_gate.wake(window)
        elif (speaker := kitchen.music) and not wake_gate.awake:
            # No conversation to pause the music for, so the announcement
            # pauses it itself and it carries on once that has been said.
            await speaker.hold()
            asyncio.create_task(carry_on_after(speaker))
        # Waking runs the wake briefing, and its first line disowns everything
        # earlier in the transcript. It has to land before anything this
        # reply depends on, or it disowns that too.
        if (briefing := introducing.get("task")) and not briefing.done():
            await briefing
        # `remember` is context the reply's own instructions cannot carry,
        # because they vanish once it has been spoken: an errand's question,
        # whose answer only arrives in the next turn.
        if remember:
            await note(remember)
        if MODEL == "gemini":
            # No per-response instructions on Gemini Live, so the instruction
            # goes in as a completed turn, marked as not anybody's words.
            await gemini_turn(f"[instruction from the house, not something anybody said] {instruction}", True)
            return
        await llm.send_client_event(
            events.ResponseCreateEvent(
                response=events.ResponseProperties(
                    output_modalities=["audio"],
                    instructions=instruction,
                )
            )
        )

    async def carry_on_after(speaker: music.Music) -> None:
        await music.wait_for_reply(lambda: gate.speaking)
        if not wake_gate.awake:
            await speaker.carry_on()

    holding_on: list[asyncio.Task | None] = [None]
    last_heard = [""]
    said_lately: deque[tuple[float, str]] = deque(maxlen=20)
    her_last: list[tuple[float, str]] = [(float("-inf"), "")]

    async def hold_on() -> None:
        """A word while a slow tool runs, unless she has already said one."""
        await asyncio.sleep(HOLD_ON_AFTER)
        if not hold_on_due(gate, wake_gate):
            return
        lang = cues.language_of(last_heard[0] or closer.last_reply or "", station.language)
        if pcm := cues.pick(GEMINI_VOICE, lang):
            logger.info(f"hold on: a tool is still running and nothing has been said; a word in {lang}")
            await cue.play(pcm)

    def working(busy: bool) -> None:
        """Hold the floor while a tool runs, and hand it back afterwards.

        Releasing also restarts the silence clock, because a tool call is a
        stretch where nobody speaks by design and the gate would otherwise
        count it against the conversation.
        """
        if busy:
            gate.hold(TOOL_PATIENCE)
            if MODEL == "gemini" and not (holding_on[0] and not holding_on[0].done()):
                holding_on[0] = asyncio.create_task(hold_on())
        else:
            gate.release()
            if holding_on[0] and not holding_on[0].done():
                holding_on[0].cancel()
            # Only refresh a conversation that is still going. Waking here
            # unconditionally would resurrect one the model had just ended —
            # silently, with no error, which is how the three previous
            # sign-off attempts failed.
            if wake_gate.awake:
                wake_gate.wake()

    h = house()
    presence = h.presence

    async def gemini_turn(text: str, reply: bool) -> None:
        """Gemini Live's way in for text. Context goes in as an incomplete
        turn of client content, which the model keeps but does not answer;
        something to say goes in as realtime text, which it answers, and
        which stays in step with the microphone audio around it."""
        session = getattr(llm, "_session", None)
        if session is None:
            logger.warning(f"gemini: no live session yet; dropping: {text[:80]}")
            return
        from google.genai import types

        logger.debug(f"gemini: {'prompting' if reply else 'noting'}: {text[:120]}")
        if reply:
            if hasattr(llm, "drop_reply"):
                llm.drop_reply(False)
            await session.send_realtime_input(text=text)
            return
        await session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=text)]),
            turn_complete=False,
        )

    async def note(text: str) -> None:
        """Add context to the conversation without provoking a reply.

        A conversation item rather than a change to the session instructions:
        rewriting the instructions would mean a full `session.update` each
        time, and an item is additive and carries its own timestamp.
        """
        from pipecat.services.openai.realtime import events

        if MODEL == "gemini":
            await gemini_turn(f"[context from the house, not something anybody said; do not reply to it] {text}", False)
            return
        if not hasattr(llm, "send_client_event"):
            return
        await llm.send_client_event(
            events.ConversationItemCreateEvent(
                item=events.ConversationItem(
                    type="message",
                    role="system",
                    content=[events.ItemContent(type="input_text", text=text)],
                )
            )
        )

    # Who the model has been told it is talking to in this conversation, so a
    # voice is only announced when it is news.
    heard_from: dict[str, str | None] = {"label": None}
    # The wake briefing in flight, so `speak` can wait for it.
    introducing: dict[str, asyncio.Task] = {}
    # Whose good morning this conversation claimed, to hand back if unsaid.
    owed_morning: list[str] = []

    async def on_identified(who: Speaker) -> None:
        """Tell the model when a voice it was not told about starts talking.

        Arrives a moment after the turn it identifies, so it shapes the next
        reply rather than the current one — which is the reply that matters
        when Nonno walks up halfway through Alex's conversation.
        """
        if station.speaker:
            who = at_station(who, station.speaker, station.name)
        if who.source not in ("voice", "voice+face") or not wake_gate.awake or who.label == heard_from["label"]:
            return
        if station.speaker and who.label == station.speaker and heard_from["label"] is None:
            return
        heard_from["label"] = who.label
        text = f"[voice] The person speaking now sounds like {spoken_names((who.label,))[0]}."
        try:
            if remembered := await asyncio.to_thread(memory.briefing, (who.label,), who.label):
                text += " " + remembered
        except Exception as err:  # noqa: BLE001
            logger.debug(f"no memory for {who.label}: {err}")
        logger.info(f"telling the model: {text}")
        await note(text)

    blank_audio.start_expiry()
    wake_takes.start_expiry()
    conversations.start_upkeep()
    takes = wake_takes.Recorder(station.id)
    if station.camera:
        voice_tap = VoiceTap(
            h.prints,
            faces=lambda: presence.recent(30),
            people_in_view=h.situation.people_in_view,
            sure_faces=lambda: presence.labels,
            on_identified=on_identified,
            face_scores=presence.face_scores,
        )
    else:
        # Where the camera cannot see the speaker, the voice is all there is:
        # the faces in the kitchen are somebody else, and nobody is learnt
        # from, because learning needs a face to vouch for the voice. Its
        # microphone is not the kitchen's either, so lessons here stay here.
        voice_tap = VoiceTap(
            StationPrints(h.prints, station.id),
            faces=lambda: (),
            people_in_view=lambda: None,
            sure_faces=lambda: (),
            on_identified=on_identified,
        )

    async def who_spoke() -> Speaker:
        heard = await voice_tap.speaker()
        return at_station(heard, station.speaker, station.name) if station.speaker else heard

    recorder = conversations.Recorder(
        station.id,
        identify=who_spoke,
        present=presence.recent if station.camera else (lambda: ()),
        audio=voice_tap.claim_turns,
    ) if station.keep_conversations else None
    if recorder and station.camera:
        voice_review.start(h.prints)
    recall = conversations.Recall(station.id, identify=who_spoke, skip=is_sign_off)

    closer = Closer(lambda: gate.speaking, lambda: wake_gate.awake, lambda why: wake_gate.sleep_now(why),
                    talking=lambda: wake_gate.in_turn, busy=lambda: gate.busy)

    def iris_said(text: str) -> None:
        her_last[0] = (time.monotonic(), text)
        closer.said(text)
        if recorder:
            recorder.said(text)
        recall.said(text)
        if correction := kitchen.check_claim(text):
            asyncio.create_task(speak(correction, listen=AWAKE_SECONDS))

    def close_after_reply() -> None:
        """End the conversation once the reply now being given has been said."""

        async def close() -> None:
            await music.wait_for_reply(lambda: gate.speaking)
            if wake_gate.awake:
                await wake_gate.sleep_now("the music is starting")

        asyncio.create_task(close())

    kitchen = kitchen_tools(
        notify=notify,
        speak=speak,
        working=working,
        identify=voice_tap.speaker,
        registry=h.registry,
        in_kitchen=presence.recent,
        station=station,
        voices=voice_tap,
        close=close_after_reply,
        takes=takes,
    )
    kitchen.register(llm)

    def asked() -> str:
        """What was said to her in the last ASKED_SPAN seconds, with her own
        question when they may be answering it ("Spengo la TV?" "Sì")."""
        now = time.monotonic()
        words = " ".join(text for at, text in said_lately if now - at <= ASKED_SPAN)
        at, reply = her_last[0]
        if now - at <= ASKED_SPAN and asked_question(reply):
            words += " " + reply
        return words

    kitchen.asked = asked

    async def music_failed(why: str) -> None:
        logger.info(f"music: telling them it did not start ({why})")
        await speak(
            f"The music you just said you were putting on did not start ({why}). Say so in "
            "one short sentence, in the language being spoken: the music did not start, and "
            "they can ask again. Nothing more."
        )

    if kitchen.music:
        kitchen.music.on_failed = music_failed

    # control_device's description lists what each device can do, from the
    # registry; a display that connects as the server starts would otherwise
    # keep a session without it for as long as it stays connected.
    try:
        await asyncio.wait_for(h.registry.devices(), 5)
    except Exception as err:  # noqa: BLE001
        logger.warning(f"device list not loaded for {station.id}'s tools: {err!r}")

    # No system message here: both realtime services already carry the prompt
    # (OpenAI as session instructions, Gemini as system_instruction). Passing
    # it twice makes Pipecat discard the context copy with a warning, which
    # reads alarmingly like the prompt was dropped altogether.
    context = LLMContext(tools=ToolsSchema(
        standard_tools=[*kitchen.schemas(), END_CONVERSATION, KEEP_TELLING],
        custom_tools={AdapterType.GEMINI: [{"google_search": {}}]} if web_search() else None,
    ))
    aggregators = LLMContextAggregatorPair(context)
    adopt_context(llm, context)

    # Order matters. EchoGate first, so the assistant's own voice can neither
    # trip the wake word nor be answered as if it were a question. WakeGate
    # second, so OpenAI hears nothing at all until someone asks for it.
    async def forget_half_heard() -> None:
        """Drop whatever is sitting in the model's input buffer."""
        from pipecat.services.openai.realtime import events

        if hasattr(llm, "send_client_event"):
            await llm.send_client_event(events.InputAudioBufferClearEvent())

    async def sign_off(text: str) -> None:
        await wake_gate.sleep_now(f"told {text!r}")

    async def end_conversation(params: FunctionCallParams) -> None:
        """The model's own sign-off, and the one that should normally fire.

        Registered here rather than through `KitchenTools`, which deliberately
        wraps every tool in `working()` to hold the microphone shut. This one
        does no I/O and needs no floor held — and going through that wrapper
        would have it re-woken on release, undoing itself.
        """
        logger.info("the model ended the conversation")
        asyncio.create_task(closer.close("the model said so", listen=lambda: not is_sign_off(last_heard[0])))
        await params.result_callback({"ok": True})

    llm.register_function(END_CONVERSATION.name, end_conversation)

    async def keep_telling(params: FunctionCallParams) -> None:
        """Registered here like end_conversation: the teller is this session's."""
        if params.arguments.get("on", True):
            teller.start()
            result = {"ok": True, "note": "Finish each part without asking whether to go on."}
        else:
            teller.stop("the model said so")
            result = {"ok": True}
        await params.result_callback(result)

    llm.register_function(KEEP_TELLING.name, keep_telling)

    async def go_on(last: bool) -> None:
        if last:
            logger.info("telling: a long while with no word; asking whether to go on")
            await speak(
                "You have been telling for some time with no word from them. Finish with "
                "one short question, whether they would like you to go on, and nothing more."
            )
            return
        logger.info("telling: nobody spoke in the pause; carrying on")
        await speak(
            "They are still listening and said nothing in the pause: go on with the next "
            "part of what you are telling. End it on its last fact, with no question "
            "('Vuoi sapere altro?', 'Vuoi che continui?' and the like): the house carries "
            "you on again."
        )

    async def introduce() -> None:
        """Tell the model who it is probably talking to, before it answers.

        Three notes: who the camera has seen (with what the household wrote
        about them), what has been remembered about them from earlier
        conversations, and what is going on in the house. Conversation items
        rather than a change to the session instructions — see `note`.

        No `response.create` follows, so this adds context without provoking
        speech: the model stays silent until actually spoken to.
        """
        try:
            # Unconditional, and before the briefing: an unrecognised visitor
            # gets no briefing at all, and they need the line drawn just as
            # much as anybody whose face is on file.
            await note(boundary())
            # Rules set since the session began, by voice or from WhatsApp.
            prompt = await asyncio.to_thread(live_prompt, station)
            if prompt != applied_prompt[0]:
                applied_prompt[0] = prompt
                logger.info("standing rules changed; updating the session's instructions")
                await task.queue_frame(
                    LLMUpdateSettingsFrame(delta=type(llm).Settings(system_instruction=prompt))
                )
            # Who the camera sees is who is talking only where it can see
            # them; elsewhere the voice note does that job.
            if station.camera and (brief := presence.briefing()):
                logger.info(f"briefing the model: {brief}")
                await note(brief)
            present = (station.speaker,) if station.speaker else presence.recent() if station.camera else ()
            if present and (
                remembered := await asyncio.to_thread(memory.briefing, present, station.speaker or None)
            ):
                logger.info(f"briefing the model: {remembered}")
                await note(remembered)
            morning = None
            if station.camera:
                for label in presence.recent():
                    if greeting := await habits.morning_greeting(label, woke=True):
                        morning = greeting
                        owed_morning.append(label)
                        await note(" ".join(greeting))
                    elif greeted := await habits.greeted_note(label):
                        await note(greeted)
            if situation := await h.situation.briefing():
                logger.info(f"briefing the model: {situation}")
                await note(situation)
            if timers := kitchen.timers_note():
                logger.info(f"briefing the model: {timers}")
                await note(timers)
            if unfinished := kitchen.unfinished_errand():
                logger.info(f"briefing the model: {unfinished}")
                await note(unfinished)
            if done := await asyncio.to_thread(errands.delivered_note, tuple(present), station):
                logger.info(f"briefing the model: {done}")
                await note(done)
            if wake_gate.by_word:
                asyncio.create_task(answer_the_wait(morning))
        except Exception as err:  # noqa: BLE001
            # Never worth losing the conversation over. Not knowing who is in
            # the room costs a less tailored answer; raising here would cost
            # the answer entirely.
            logger.warning(f"could not brief the model on who is here: {err}")

    async def answer_the_wait(morning: tuple[str, str] | None) -> None:
        """Speak first when the wake word was all anybody said."""
        await asyncio.sleep(WAIT_FOR_WORDS)
        if not wake_gate.awake or wake_gate.spoken_to or wake_gate.spoke or gate.speaking:
            return
        if morning:
            logger.info("wake word and then silence; giving the good morning unasked")
            await speak(morning[0], listen=AWAKE_SECONDS)
        elif station.camera and presence.recent():
            logger.info("wake word and then silence; showing that she is listening")
            await speak(
                "Somebody said your name a moment ago and has said nothing since: they are "
                "waiting for you. Show you are listening with a word or two in their "
                "language, such as 'Sì?' or 'Dimmi', and nothing more.",
                listen=AWAKE_SECONDS,
            )

    async def hand_back_morning(labels: list[str]) -> None:
        for label in labels:
            if released := await habits.release_morning(label):
                logger.info(f"the good morning to {label} was never said; handed back ({released} claims)")

    def on_wake_state(awake: bool) -> None:
        notify(awake=awake)
        if not awake:
            teller.stop("the conversation is over")
            if recorder:
                asyncio.create_task(recorder.end())
            asyncio.create_task(recall.end())
        if speaker := kitchen.music:
            asyncio.create_task(speaker.hold() if awake else speaker.carry_on())
        if not awake and owed_morning:
            if not wake_gate.spoke:
                asyncio.create_task(hand_back_morning(list(owed_morning)))
            owed_morning.clear()
        # The background look pauses while somebody is talking in the
        # kitchen: the camera is asked directly when it matters, and a look
        # mid-conversation only costs money. A conversation elsewhere leaves
        # it alone, since that is when the kitchen is unattended.
        if station.camera:
            h.situation.pause_looking(awake)
        if awake:
            voice_tap.forget_turns()
            seen = (station.speaker,) if station.speaker else presence.recent() if station.camera else ()
            heard_from["label"] = seen[0] if len(seen) == 1 else None
            introducing["task"] = asyncio.create_task(introduce())

    distress = DistressNet(
        alerted_at=lambda: kitchen.alerted_at,
        alert=lambda text: kitchen.alert_family(
            f"Heard: \"{text}\"",
            "Raised automatically from what was said; the assistant had not raised it herself.",
        ),
        tell_model=speak,
    )

    gate = EchoGate()
    wake_gate = WakeGate(
        on_state=on_wake_state,
        on_sleep=forget_half_heard,
        station=station.id,
        arbiter=h.wake,
        port=station.wake_port,
        on_words=lambda words: notify(wake_word=words[0]),
        takes=takes,
    )
    teller = Teller(
        go_on,
        # Anyone the camera can see, or has known in the last minute and a
        # half; a face looking down at a puzzle is not a face that has gone.
        present=(lambda: presence.people_in_view != 0 or bool(presence.recent()))
        if station.camera else (lambda: True),
        free=lambda: wake_gate.awake and not gate.speaking and not gate.busy,
    )

    async def walked_off(seconds: float) -> None:
        teller.stop("they walked out of view")
        for _ in range(40):
            if not gate.busy:
                break
            await asyncio.sleep(0.25)
        if gate.speaking:
            await cancel_reply()
            await gate.broadcast_interruption()
        await speak(WALKED_OFF.format(seconds=round(seconds)))

    async def came_back() -> None:
        await note(CAME_BACK)

    departure = Departure(
        lambda: presence.people_in_view, lambda: wake_gate.awake, walked_off, came_back
    ) if station.camera else None

    def heard_words() -> None:
        closer.heard()
        wake_gate.heard_words()
        teller.heard()
        if departure:
            departure.heard()

    def heard_utterance(said: str) -> None:
        last_heard[0] = said
        distress.heard(said)
        teller.judge(said)
        if recorder:
            recorder.heard(said)
        recall.heard(said)

    cue = Cue()
    if MODEL == "gemini":
        asyncio.create_task(asyncio.to_thread(cues.ensure, GEMINI_VOICE))
    pipeline = Pipeline([
        transport.input(),
        gate,
        wake_gate,
        teller,
        # After the wake gate, so it only ever hears what the model hears.
        voice_tap,
        aggregators.user(),
        # Wedged between the aggregator and the model deliberately. The model
        # pushes transcriptions upstream, and the aggregator swallows them, so
        # this is the only position that sees one.
        SignOff(
            on_sign_off=sign_off,
            still_open=lambda: wake_gate.awake and not closer.pending,
            cancel_reply=cancel_reply,
            on_noise=lambda: wake_gate.sleep_now("only noise since the last words"),
            on_blank=voice_tap.keep_last_turn if station.id == KITCHEN.id else None,
            on_words=heard_words,
            on_utterance=heard_utterance,
            on_piece=lambda text: said_lately.append((time.monotonic(), text)),
            faint=voice_tap.faint,
            on_faint=distress.heard,
            judge=lambda said, before: asyncio.to_thread(goodbye_meant, said, before),
            last_reply=lambda: closer.last_reply,
            close_after_reply=closer.close,
        ),
        llm,
        BotWords(iris_said),
        cue,
        transport.output(),
        aggregators.assistant(),
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=None,
        # Tool names, so the display can say what it is checking. Never the
        # arguments or results: those are messages, names and medication.
        rtvi_observer_params=RTVIObserverParams(
            function_call_report_level={"*": RTVIFunctionCallReportLevel.NAME}
        ),
    )

    rebuilding = False

    async def rebuild(why: str) -> None:
        """Drop this session so the display reconnects to a fresh one."""
        nonlocal rebuilding
        if rebuilding:
            return
        rebuilding = True
        logger.error(f"{why}; rebuilding the session, the display will reconnect")
        await task.cancel()

    errors: deque[float] = deque(maxlen=ERROR_BURST)

    @task.event_handler("on_pipeline_error")
    async def _pipeline_error(_task, frame):
        """A burst of model connection errors means the socket is gone."""
        text = str(getattr(frame, "error", frame))
        if "insufficient_quota" in text:
            # The model closes the socket after this and the health watch
            # rebuilds as usual; an idle session asks for nothing, so that
            # settles by itself. What nobody would otherwise know is why the
            # assistant has stopped answering.
            logger.error(f"OpenAI has no credit left; {station.id} cannot answer")
            asyncio.create_task(h.out_of_credit())
            return
        if not any(s in text for s in ("Error sending client event", "Error connecting", "Error receiving")):
            return
        errors.append(time.monotonic())
        if len(errors) == ERROR_BURST and errors[-1] - errors[0] <= ERROR_WINDOW:
            # Not awaited here: this runs inside the task's own frame handling.
            asyncio.create_task(rebuild(f"model connection failing ({text[:120]})"))

    async def watch_health() -> None:
        """Catch the two silent deaths: the model's socket, and the microphone."""
        while True:
            await asyncio.sleep(HEALTH_SECONDS)
            # Gemini's equivalent is its connection task. When Google refused
            # the hourly reconnect (credit gone, 2026-10-18 15:00) that task
            # died with the error and nothing noticed: the station still woke
            # on "alexa" and listened forever with no model behind it.
            receiving = getattr(llm, "_receive_task", None) or getattr(llm, "_connection_task", None)
            if receiving is not None and receiving.done() and not getattr(llm, "_disconnecting", False):
                if time.monotonic() - _credit_refused[0] < 60:
                    logger.error(f"{MODEL} has no credit left; {station.id} cannot answer")
                    asyncio.create_task(h.out_of_credit())
                await rebuild("the model connection has closed")
                return
            if gate.last_audio and time.monotonic() - gate.last_audio > MIC_SILENCE:
                await rebuild(f"no audio from the display for {MIC_SILENCE:.0f}s")
                return

    display = h.display(station)

    # What the now-playing bar was last told, so the page hears of changes
    # only; reset when a page connects, so a reloaded one is told afresh.
    music_shown: list = [object()]

    async def watch_music(speaker: music.Music) -> None:
        """Keep the page's now-playing bar in step with this station's player."""
        while True:
            try:
                await asyncio.wait_for(speaker.changed.wait(), MUSIC_LOOK)
                # Home Assistant takes a moment to report what it was just told.
                await asyncio.sleep(0.7)
            except asyncio.TimeoutError:
                pass
            speaker.changed.clear()
            try:
                now = await speaker.now_playing()
            except Exception as err:  # noqa: BLE001
                logger.debug(f"music: could not read {speaker.player}: {err}")
                continue
            if now != music_shown[0]:
                music_shown[0] = now
                notify(music=now)

    @transport.event_handler("on_client_connected")
    async def _connected(_transport, client):
        logger.info(f"{station.id} display connected")
        h.display(station, start=True).up()
        # Tells the page where it is, whether to enable its Lights button,
        # and that it starts out asleep waiting for the wake word. Timers go
        # too, so a reloaded page picks up any countdown already running.
        notify(
            station={"id": station.id, "name": station.label, "theme": station.theme,
                     "language": station.language, "standby": station.standby,
                     "look": station.look},
            lights=bool(light),
            awake=False,
            wake_word=(wake_gate.words or wake_words(station.id))[0],
        )
        kitchen.publish()
        if speaker := kitchen.music:
            music_shown[0] = object()
            speaker.changed.set()

    @transport.event_handler("on_client_disconnected")
    async def _disconnected(_transport, client):
        logger.info(f"{station.id} display disconnected")
        display.down()
        await task.cancel()

    @transport.event_handler("on_app_message")
    async def _button(_transport, message, _sender):
        """Handle the display's buttons.

        Stop exists because EchoGate deafens the microphone while the
        assistant speaks, so interrupting by voice is impossible; this is the
        only way to cut a long answer short.
        """
        kind = message.get("kind") if isinstance(message, dict) else None

        if kind == "stop":
            logger.info("stop pressed")
            # Stop ends a telling too: on 11-26 it cut each part and the next
            # began 4.7 s later, twice, until she ran out of parts.
            teller.stop("stop pressed")
            await cancel_reply()
            await gate.broadcast_interruption()

        elif kind == "timer":
            # The button and the spoken request set the same kind of timer, so
            # "how long is left?" works regardless of which started it.
            minutes = message.get("minutes")
            if minutes:
                await kitchen.set_timer(minutes=minutes, label=station.id)
            else:
                await kitchen.cancel_timer(label=station.id)

        elif kind == "music" and (speaker := kitchen.music):
            # The now-playing bar. While Iris is listening the music is held,
            # so play there means "once we have finished", as said aloud.
            action = message.get("action")
            logger.info(f"music: {action} pressed")
            try:
                if action == "pause":
                    await speaker.control("pause")
                elif action == "play":
                    await (speaker.control("resume") if wake_gate.awake else speaker.resume_now())
                elif action in ("louder", "quieter"):
                    await speaker.step_volume(1 if action == "louder" else -1)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"music: {action} from the display failed: {err}")
                notify(error="The music did not respond.")
            speaker.changed.set()

        elif kind == "lights":
            if not light:
                return
            try:
                await ha_call("light", "toggle", {"entity_id": light})
            except Exception as err:  # noqa: BLE001
                logger.warning(f"could not toggle {light}: {err}")
                notify(error="The lights did not respond.")

    async def keep_session_fresh() -> None:
        """Rebuild the model connection before OpenAI tears it down.

        Observed 2026-10-05 16:50:37: `received 1001 (going away) Your session
        hit the maximum duration of 60 minutes`, then five thousand error
        frames in under a second as the queued audio all failed at once. The
        service stayed "active (running)" throughout, the wake word kept
        working, and the display showed no fault — it had simply stopped being
        able to hear.

        Ending the whole session, rather than reconnecting the socket
        underneath it. Pipecat does offer `reset_conversation()`, but called
        from here it cancels the pipeline worker and then hangs — measured,
        not assumed. Dropping the session instead uses the recovery path the
        display already exercises on every deploy: the page notices within
        two seconds, reconnects, and a new pipeline is built with a fresh
        hour on it. Timers survive because they live in this process, not in
        the session.

        The gate being asleep is what makes this invisible: between
        conversations there is nothing to interrupt and nothing to forget.
        """
        await asyncio.sleep(SESSION_RENEW)
        while wake_gate.awake or gate.speaking:
            if time.monotonic() - started > SESSION_LIMIT:
                logger.warning("renewing the model session mid-conversation")
                break
            await asyncio.sleep(5)
        logger.info(
            f"renewing the model session after {(time.monotonic() - started) / 60:.0f} "
            "min; the display will reconnect"
        )
        await task.cancel()

    built_prompt = applied_prompt[0]

    async def prompt_watch() -> None:
        """On Gemini, renew the session once its instructions are out of date.

        Pipecat keeps a change of system_instruction for Gemini Live but never
        sends it ("runtime update ... is not currently supported"), so a rule
        or fact set since the session began waited for the 50-minute renewal.
        Checked between conversations, so the renewal interrupts nothing.
        """
        while True:
            await asyncio.sleep(PROMPT_CHECK)
            if wake_gate.awake or gate.speaking:
                continue
            if await asyncio.to_thread(live_prompt, station) != built_prompt:
                logger.info("the instructions have changed; renewing the model session so they apply")
                await task.cancel()
                return

    # Nudges wait for an empty floor: `busy` is true while a conversation is
    # going or the assistant is mid-sentence, and a reminder that interrupts
    # one is a reminder that gets the whole thing switched off.
    # Both of these speak unasked, so both take the same view of "busy": a
    # conversation in progress outranks anything either of them has to say.
    busy = lambda: wake_gate.awake or gate.speaking  # noqa: E731
    # Every station delivers the errands sent to it. Reminders, and errands
    # sent nowhere in particular, go to a person the camera has recognised,
    # so only where it can see; one session doing it is the only way each is
    # delivered once.
    nudgers = [Errands(presence=presence, speak=speak, busy=busy, station=station)]
    if station.errands:
        nudgers.append(Reminders(presence=presence, speak=speak, busy=busy))

    logger.info(
        f"voice agent ready at {station.id} (model={MODEL}, name={NAME}, "
        f"{'camera' if station.camera else 'voice only'})"
    )
    async def house_changed(text: str) -> None:
        """What changes during a conversation reaches it as it happens; the
        rest waits for the next wake briefing."""
        if not wake_gate.awake:
            return
        try:
            await note(
                f"[house, {datetime.now().strftime('%H:%M')}] {text}. Background only: "
                "mention it only if it matters to what is being discussed."
            )
        except Exception as err:  # noqa: BLE001
            logger.debug(f"could not pass on a house change: {err}")

    started = time.monotonic()
    renewal = asyncio.create_task(keep_session_fresh())
    instructions = asyncio.create_task(prompt_watch()) if MODEL == "gemini" else None
    health = asyncio.create_task(watch_health())
    playing = asyncio.create_task(watch_music(kitchen.music)) if kitchen.music else None
    h.situation.listen(house_changed)
    for nudger in nudgers:
        nudger.start()
    watching_away = asyncio.create_task(departure.run()) if departure else None

    def interrupted() -> str | None:
        if wake_gate.awake:
            return f"a conversation at {station.id}"
        if gate.speaking:
            return f"Iris speaking at {station.id}"
        if kitchen.timers_running:
            return f"a timer at {station.id}"
        return None

    _sessions[task] = interrupted
    try:
        await PipelineRunner(handle_sigint=runner_args.handle_sigint).run(task)
    finally:
        _sessions.pop(task, None)
        h.situation.unlisten(house_changed)
        distress.cancel()
        renewal.cancel()
        if instructions:
            instructions.cancel()
        if playing:
            playing.cancel()
        health.cancel()
        if watching_away:
            watching_away.cancel()
        # The display is gone until it reconnects; the watch decides whether
        # that is a blip or something to fix.
        display.down()
        for nudger in nudgers:
            await nudger.stop()
        if recorder:
            await recorder.end()
        await recall.end()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
