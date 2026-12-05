#!/usr/bin/env python3
"""Who is talking, as opposed to who is in the room.

The camera says who is *in the kitchen*. With Alex and Nonno both there,
that does not say which of them asked for the bedroom light — and the answer
decides whether the light comes on. So each utterance is also matched against
a voiceprint, locally, and the two kinds of evidence are combined.

How it works:

- `VoiceTap` sits right after the wake gate, so it only ever hears audio the
  model is hearing too: nothing before the wake word, nothing while the
  assistant itself is speaking (the echo gate has already dropped that). It
  keeps the last few seconds and cuts one segment per user turn, using the
  model's own speech-start/stop events.
- Each segment becomes a 256-number embedding (WeSpeaker ResNet34, ONNX, on
  the CPU: ~0.1 s for a 4 s sentence). **Only embeddings are kept**, never
  audio; they cannot be turned back into speech. They live in `voices/`,
  owner-only, and never leave the machine.
- Profiles learn by themselves, but only from turns where the camera is sure:
  exactly one recognised face and nobody else in view. That is the one moment
  the assistant knows whose voice it is hearing without being told. A sample
  that disagrees badly with an established profile is not added, so a
  television talking while Alex stands alone cannot slowly become him.

How far to trust it: the model separates different people well (10/10 on
distinct voices in testing, enrolled in English and tested in Italian), but
similar voices land close together, and a far-field microphone in a kitchen
is not a studio. So a voice match needs a clear score *and* a clear lead over
the next profile, and anything short of that falls back to the camera, and
anything short of that is "unknown" — which the access rules treat as a
stranger.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger

import blank_audio
import config
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)

# The user aggregator resolves the proposed frames and swallows them, sending
# the resolved User*SpeakingFrame upstream instead; a tap in front of it sees
# only those. Either is a turn boundary.
STARTED = (ProposedUserStartedSpeakingFrame, UserStartedSpeakingFrame)
STOPPED = (ProposedUserStoppedSpeakingFrame, UserStoppedSpeakingFrame)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

MODEL = Path(
    os.environ.get(
        "KITCHEN_VOICE_ID_MODEL",
        Path(__file__).with_name("models") / "wespeaker_en_voxceleb_resnet34_LM.onnx",
    )
)
VOICES = Path(os.environ.get("KITCHEN_VOICES", config.data("voices")))

# A match needs both. ACCEPT is the cosine similarity to the profile; MARGIN
# is the lead over the next-best profile, so that two similar voices do not
# get confidently confused with each other. Tune from the journal, which logs
# every score.
ACCEPT = float(os.environ.get("KITCHEN_VOICE_ACCEPT", "0.60"))
MARGIN = float(os.environ.get("KITCHEN_VOICE_MARGIN", "0.08"))
# How sure a voice must be to displace a station's default speaker (at_station).
STATION_OVERRIDE = 0.80

# Below this, a voice is positively *not* that person. Used to stop the camera
# vouching for someone whose established voiceprint says otherwise. Measured
# with the real model: the same voice scores 0.72-0.86 against its own
# profile even across languages, a different voice 0.37-0.44, so 0.50 sits
# in the gap. It was 0.30, which let a stranger standing next to Alex
# be taken for him because the camera could only see Alex.
REJECT = float(os.environ.get("KITCHEN_VOICE_REJECT", "0.50"))

# The camera's face recognition, from Frigate's `sub_label_score`. Frigate
# names nobody below its recognition_threshold, 0.90, so that is the floor;
# 307 kitchen recognitions to 10-31 ran p25 0.934, median 0.956, p75 0.970
# (Alex's median 0.927, Nonno's 0.946). At most the camera raises its
# person's voice score by one MARGIN, at a perfect 1.0; a face at the floor
# adds nothing. Named without a score, it counts half. When the blend falls
# short, a face decides on its own only from FACE_SURE, the bottom quarter
# of recognitions being the unsure ones.
FACE_FLOOR = float(os.environ.get("KITCHEN_FACE_FLOOR", "0.90"))
FACE_SURE = float(os.environ.get("KITCHEN_FACE_SURE", "0.93"))
FACE_WEIGHT = float(os.environ.get("KITCHEN_FACE_WEIGHT", str(MARGIN)))
FACE_BINARY = 0.5

# How many samples a profile needs before it is used at all, and before it is
# trusted to veto the camera.
MIN_SAMPLES = int(os.environ.get("KITCHEN_VOICE_MIN_SAMPLES", "3"))
MATURE = int(os.environ.get("KITCHEN_VOICE_MATURE", "8"))
MAX_SAMPLES = int(os.environ.get("KITCHEN_VOICE_MAX_SAMPLES", "40"))

# Learning from the camera's sure moments. On by default: without it nobody
# would ever enrol, and the feature would exist only on paper.
LEARN = os.environ.get("KITCHEN_VOICE_LEARN", "1") == "1"

# Shortest stretch worth embedding. Under a second the embedding is mostly
# noise, and "yes" or "no" say very little about whose voice it was.
MIN_SECONDS = float(os.environ.get("KITCHEN_VOICE_MIN_SECONDS", "1.0"))
MAX_SECONDS = 12.0

# The model's speech-start event arrives a little after speech really began,
# so the segment reaches back this far before it.
LEAD_SECONDS = 0.8

# How long a turn's identification stays the answer to "who is speaking".
FRESH_SECONDS = float(os.environ.get("KITCHEN_VOICE_FRESH", "45"))

# A turn whose speech (`levels`, speech_db) stayed under this is too faint to
# be anybody talking, however it is transcribed: on 2026-10-31 Gemini turned
# turns of -71 to -60 dBFS in an empty kitchen into "I'm going to go to the
# store", "Ciao" and the rest, and a habit was recorded from one. Its words
# are not taken as said (SignOff), it keeps no transcript line, and tools
# that change things refuse (`faint`). Speech from across the kitchen
# arrives some 20 dB under the -35 of near speech, so the line is drawn below
# it, and the wake word and turn floors in bot.py keep most of the rest from
# starting at all.
FAINT_TURN = float(os.environ.get("KITCHEN_VOICE_FAINT_TURN_DB", "-60"))
# How long after such a turn a tool call is still taken as its answer.
FAINT_SECONDS = 30.0

# Teaching by voice (Alex: "this is Rosa talking, learn her voice").
# Absolute scores do not separate people at the far-field microphone — Nonno
# scores 0.52-0.79 against Alex's profile and 0.61-0.87 against his own —
# so a lesson sentence is judged against the teacher *relatively*, and only a
# score this high is taken as the teacher's own voice outright (Alex
# against his own profile: 0.89-0.90).
LIKE_TEACHER = 0.85
# A whole lesson whose centre sits this close to the teacher's was the teacher
# talking. Rosa's camera-learnt profile, which was Alex, sat at 0.94;
# Alex and Nonno, two different men, at 0.79.
SAME_AS_TEACHER = 0.88
LESSON_SECONDS = 180
LESSON_TARGET = 6
# Tries at one sentence before moving on to the next.
SENTENCE_TRIES = 2

# Sentences read aloud in a lesson, the way the phones and Alexa have you
# read theirs. Statements, never requests: the model hears them as well, and
# "turn off the lights" read out is a request it might carry out. Four to six
# seconds each, and between them most of the sounds of the language.
PROMPTS = {
    "en": (
        "The quick brown fox jumps over the lazy dog near the river bank.",
        "My favourite season is autumn, when the leaves turn red and gold.",
        "On Sunday mornings we often walk to the market to buy fresh bread.",
        "The old clock in the hallway has been ticking for nearly fifty years.",
        "A cup of strong coffee and a slice of toast is all I need for breakfast.",
        "When it rains in the evening, I like to sit by the window and read.",
        "Thirty-six yellow balloons floated slowly over the village square.",
        "Every summer the whole family meets at the seaside for a long lunch.",
        "She found a small silver key hidden underneath the kitchen table.",
        "The train to Turin was late again, so we had a coffee at the station.",
    ),
    "it": (
        "Il sole d'autunno illumina le colline e le foglie diventano rosse.",
        "La domenica mattina andiamo spesso al mercato a comprare il pane fresco.",
        "Il vecchio orologio del corridoio funziona da quasi cinquant'anni.",
        "Una tazza di caffè e una fetta di pane tostato mi bastano per colazione.",
        "Quando piove la sera, mi piace sedermi vicino alla finestra a leggere.",
        "Ogni estate tutta la famiglia si ritrova al mare per un lungo pranzo.",
        "Ha trovato una piccola chiave d'argento sotto il tavolo della cucina.",
        "Il treno per Torino era di nuovo in ritardo, così abbiamo preso un caffè.",
        "Mio nonno coltivava pomodori, zucchine e basilico nel suo orto.",
        "Le campane della chiesa suonano a mezzogiorno in punto ogni giorno.",
    ),
}
# How far back "that was Nonno talking" may reach.
CORRECT_SECONDS = 120


@dataclass(frozen=True)
class Match:
    label: str | None
    score: float
    margin: float | None  # lead over the runner-up; None when only one profile exists
    scores: dict[str, float]


@dataclass(frozen=True)
class Speaker:
    """The best answer to "who just spoke"."""

    label: str | None
    source: str  # "voice", "face", "station" (stations.yaml `speaker`), or "unknown"
    detail: str = ""
    # Every profile's score, when the voice was matched; for at_station.
    scores: dict[str, float] | None = field(default=None, compare=False, hash=False)

    @property
    def known(self) -> bool:
        return self.label is not None


@dataclass
class Turn:
    """One sentence heard, kept briefly so it can be corrected afterwards,
    and so the transcript line it became can keep its audio."""

    at: float
    vector: np.ndarray | None = None  # None when too short to embed
    label: str | None = None          # who it was taken for
    learned: str | None = None        # the profile it was added to, if any
    pcm: bytes = b""
    rate: int = 16000
    scores: dict[str, float] | None = None
    claimed: bool = False             # a transcript line has its audio
    faint: bool = False               # under FAINT_TURN: nobody talking


@dataclass
class Lesson:
    """Sentences gathered for one person's voice, held back until the end so
    that a lesson which turns out to be the teacher talking can be thrown
    away whole."""

    person: str
    teacher: str
    start_over: bool
    on_over: Callable[[dict], Awaitable[None]] | None
    samples: list[np.ndarray] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    # A lesson with sentences to read (`language` set): what was heard since
    # the current one was given, as (seconds, vector, why refused or None),
    # until next_sentence decides which reading it was.
    language: str | None = None
    sentences: tuple[str, ...] = ()
    at: int = 0
    tries: int = 0
    asked_at: float = 0.0
    heard: list[tuple[float, np.ndarray, str | None]] = field(default_factory=list)

    @property
    def own(self) -> bool:
        """Alex teaching his own voice: nobody else's to keep out."""
        return self.person == self.teacher

    @property
    def sentence(self) -> str | None:
        return self.sentences[self.at] if self.at < len(self.sentences) else None


class VoicePrints:
    """The embedding model and the household's voice profiles."""

    def __init__(self, model: Path = MODEL, store: Path = VOICES) -> None:
        self._model_path = model
        self._store = store
        self._extractor = None
        self._profiles: dict[str, np.ndarray] = {}
        self._lock = asyncio.Lock()
        self._loaded = False

    # -- the model ------------------------------------------------------------

    def _ensure_model(self):
        if self._extractor is None:
            import sherpa_onnx

            config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(self._model_path), num_threads=2
            )
            if not config.validate():
                raise RuntimeError(f"cannot load the voice model {self._model_path}")
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        return self._extractor

    def embed_blocking(self, audio: np.ndarray, rate: int = 16000) -> np.ndarray:
        extractor = self._ensure_model()
        stream = extractor.create_stream()
        stream.accept_waveform(rate, audio.astype(np.float32))
        stream.input_finished()
        vector = np.asarray(extractor.compute(stream), dtype=np.float32)
        return vector / (np.linalg.norm(vector) + 1e-9)

    async def embed(self, audio: np.ndarray, rate: int = 16000) -> np.ndarray:
        async with self._lock:
            return await asyncio.to_thread(self.embed_blocking, audio, rate)

    # -- profiles ---------------------------------------------------------------

    def _path(self, label: str) -> Path:
        safe = "".join(c if c.isalnum() else "_" for c in label)
        return self._store / f"{safe}.npy"

    def load(self) -> dict[str, np.ndarray]:
        """The profiles voices are matched against."""
        return self.stored()

    def stored(self) -> dict[str, np.ndarray]:
        """The profiles in this store, which lessons and learning change."""
        if self._loaded:
            return self._profiles
        self._loaded = True
        if not self._store.exists():
            return self._profiles
        for path in sorted(self._store.glob("*.npy")):
            try:
                samples = np.load(path)
                label = (path.with_suffix(".label").read_text().strip()
                         if path.with_suffix(".label").exists() else path.stem)
                self._profiles[label] = samples.reshape(-1, samples.shape[-1])
            except Exception as err:  # noqa: BLE001
                logger.warning(f"could not read voice profile {path.name}: {err}")
        if self._profiles:
            logger.info(
                "voice profiles: "
                + ", ".join(f"{k} ({len(v)})" for k, v in self._profiles.items())
            )
        return self._profiles

    def samples(self, label: str) -> int:
        return len(self.load().get(label, ()))

    def heard_here(self, label: str) -> bool:
        """Whether the profile `label` is matched by was learnt through this
        store's microphone."""
        return label in self.stored()

    def add(self, label: str, vector: np.ndarray) -> int:
        """Add one sample to a profile, oldest dropped past the cap."""
        current = self.stored().get(label)
        stacked = vector[None, :] if current is None else np.vstack([current, vector[None, :]])
        stacked = stacked[-MAX_SAMPLES:]
        self._save(label, stacked)
        return len(stacked)

    def remove(self, label: str, vector: np.ndarray) -> bool:
        """Take one sample back out of a profile: a sentence it learnt from
        somebody else."""
        samples = self.stored().get(label)
        if samples is None:
            return False
        same = samples @ vector > 0.999
        if not same.any():
            return False
        kept = samples[~same]
        if len(kept):
            self._save(label, kept)
        else:
            self.forget(label)
        return True

    def _save(self, label: str, stacked: np.ndarray) -> None:
        self.stored()[label] = stacked
        self._store.mkdir(parents=True, exist_ok=True)
        self._store.chmod(0o700)
        path = self._path(label)
        np.save(path, stacked)
        path.chmod(0o600)
        path.with_suffix(".label").write_text(label)

    def forget(self, label: str) -> bool:
        profiles = self.stored()
        existed = profiles.pop(label, None) is not None
        for suffix in (".npy", ".label"):
            self._path(label).with_suffix(suffix).unlink(missing_ok=True)
        return existed

    def centroid(self, label: str) -> np.ndarray | None:
        samples = self.load().get(label)
        if samples is None or len(samples) < MIN_SAMPLES:
            return None
        mean = samples.mean(axis=0)
        return mean / (np.linalg.norm(mean) + 1e-9)

    def match(self, vector: np.ndarray) -> Match:
        scores = {}
        for label in self.load():
            if (centre := self.centroid(label)) is not None:
                scores[label] = float(centre @ vector)
        if not scores:
            return Match(None, 0.0, None, {})
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best, score = ranked[0]
        margin = score - ranked[1][1] if len(ranked) > 1 else None
        # A lead is required, so one profile on its own never identifies
        # anybody. Measured: with only Alex enrolled, Nonno's voice
        # scored 0.80 against Alex's profile — as high as Alex's
        # own — because two adult men are simply close in this model's
        # space. The score alone says "a man"; only the lead says which.
        confident = score >= ACCEPT and margin is not None and margin >= MARGIN
        return Match(best if confident else None, score, margin, scores)

    def mistaken_for(self, label: str, samples: np.ndarray | None = None) -> dict[str, int]:
        """How many of each other person's own samples would sound more like
        `label` than like them, with `samples` as its profile or as it is
        now. A lesson is judged by this before it is kept.

        Each sample is scored against its owner's profile without it (leave
        one out); with it, every sample would vouch for itself. Only samples
        kept in this store count: they were heard through the same
        microphone as the lesson, and another microphone's say little."""
        profile = samples if samples is not None else self.load().get(label)
        if profile is None or len(profile) < MIN_SAMPLES:
            return {}
        mean = profile.mean(axis=0)
        target = mean / (np.linalg.norm(mean) + 1e-9)
        mistaken = {}
        for other, stack in self.stored().items():
            if other == label or len(stack) <= MIN_SAMPLES:
                continue
            rest = stack.sum(axis=0)[None, :] - stack
            rest /= np.linalg.norm(rest, axis=1, keepdims=True) + 1e-9
            own = np.einsum("ij,ij->i", stack, rest)
            theirs = stack @ target
            if count := int(((theirs >= ACCEPT) & (theirs > own)).sum()):
                mistaken[other] = count
        return mistaken


_prints: VoicePrints | None = None


def voiceprints() -> VoicePrints:
    """One model and one set of profiles for the process, across sessions."""
    global _prints
    if _prints is None:
        _prints = VoicePrints()
    return _prints


class StationPrints(VoicePrints):
    """The household's profiles as heard at a station whose microphone is
    not the kitchen's, with that station's own samples in front of them.

    Alex's profile was learnt on the kitchen Echo; through the S9 he
    scored 0.67-0.75 for himself and 0.80-0.88 for Nonno (2026-10-31).
    Readings there, added to the one profile, would pull it toward a
    voice the kitchen hears as Nonno's. So what a lesson here teaches stays
    here, in `voices/<station>/`: once someone has `MIN_SAMPLES` of their own
    here, they stand in for that person's kitchen profile here, and the
    kitchen never sees them. Everyone else is matched by their kitchen
    profile as before."""

    def __init__(self, base: VoicePrints, station: str) -> None:
        super().__init__(model=base._model_path, store=base._store / station)
        self._base = base

    async def embed(self, audio: np.ndarray, rate: int = 16000) -> np.ndarray:
        return await self._base.embed(audio, rate)

    def embed_blocking(self, audio: np.ndarray, rate: int = 16000) -> np.ndarray:
        return self._base.embed_blocking(audio, rate)

    def load(self) -> dict[str, np.ndarray]:
        profiles = dict(self._base.load())
        profiles.update({k: v for k, v in self.stored().items() if len(v) >= MIN_SAMPLES})
        return profiles

    def heard_here(self, label: str) -> bool:
        return len(self.stored().get(label, ())) >= MIN_SAMPLES


def face_weight(confidence: float | None) -> float:
    """How far a face recognition counts, 0 to 1: Frigate's score from its
    own naming floor (`FACE_FLOOR`) to certain, or `FACE_BINARY` when the
    face was named but no score came with it."""
    if confidence is None:
        return FACE_BINARY
    return min(1.0, max(0.0, (confidence - FACE_FLOOR) / (1.0 - FACE_FLOOR)))


def resolve(
    voice: Match | None,
    faces: tuple[str, ...],
    people_in_view: int | None,
    prints: VoicePrints | None = None,
    face_scores: dict[str, float] | None = None,
) -> Speaker:
    """Combine the voice and the camera into one answer.

    The camera only ever counts for the one person it recognised when it
    sees nobody else (the one-face rule). Then, in order:

    1. **Blend.** That person's voice score is raised by
       `FACE_WEIGHT * face_weight(confidence)`, everyone else's stays as
       heard, and the best blended score is the speaker when it reaches
       `ACCEPT` with a lead of `MARGIN`. A confident voice still wins on its
       own, but against a face it now needs `MARGIN` plus that raise, more
       the surer the camera is. A weak voice leaning the camera's way is
       carried over the line by it. As `FACE_WEIGHT` is `MARGIN`, the camera
       can confirm the voice's choice or leave it unknown, never reverse it.
    2. **Veto.** Camera sees only X, but X's established voice
       (`MATURE`) scores under `REJECT`: unknown.
    3. **Camera, sure.** Otherwise the face, if it is sure (`FACE_SURE`)
       and the voice does not clearly prefer somebody else (a lead of
       `MARGIN`). Both weak, or the two disagreeing, is unknown.
    4. **Camera alone**, when there is no voice to go by: silence for
       longer than `FRESH_SECONDS`, a turn too short, no profiles.

    Unknown is the safe answer to "which", because unknown is treated as a
    stranger. The camera cannot see the spot right in front of the display,
    so a speaker it misses while it sees somebody else is ordinary.
    """
    sure_face = (
        faces[0] if len(faces) == 1 and (people_in_view is None or people_in_view <= 1) else None
    )
    heard = dict(voice.scores) if voice and voice.scores else {}
    confidence = (face_scores or {}).get(sure_face) if sure_face else None
    face_note = (
        f"face {confidence:.2f}" if confidence is not None else "face, no score"
    ) if sure_face else ""

    if heard:
        weight = FACE_WEIGHT * face_weight(confidence) if sure_face else 0.0
        blended = {k: v + (weight if k == sure_face else 0.0) for k, v in heard.items()}
        ranked = sorted(blended.items(), key=lambda kv: -kv[1])
        best, score = ranked[0]
        lead = score - ranked[1][1] if len(ranked) > 1 else None
        need = MARGIN
        if sure_face and sure_face not in heard and sure_face != best:
            # Somebody with no voice profile to raise still counts against.
            need += weight
        if score >= ACCEPT and lead is not None and lead >= need:
            detail = f"voice {heard[best]:.2f}, lead {lead:.2f}"
            if voice.label == best:
                return Speaker(best, "voice", detail, voice.scores)
            return Speaker(best, "voice+face", f"{detail} with the {face_note}", voice.scores)
        if voice.label and sure_face and sure_face != voice.label:
            return Speaker(
                None, "unknown",
                f"voice suggests {voice.label} (lead {voice.margin:.2f}) but the camera sees "
                f"only {sure_face} ({face_note})",
            )

    if sure_face:
        face = sure_face
        mine = heard.get(face)
        if mine is not None and prints and prints.samples(face) >= MATURE and mine < REJECT:
            return Speaker(
                None, "unknown",
                f"camera sees only {face}, but the voice does not match them ({mine:.2f})",
            )
        if mine is not None:
            top, top_score = max(heard.items(), key=lambda kv: kv[1])
            if top != face and top_score - mine >= MARGIN:
                return Speaker(
                    None, "unknown",
                    f"camera sees only {face} ({face_note}), but the voice is nearer {top} "
                    f"({top_score:.2f} against {mine:.2f})",
                )
            if confidence is not None and confidence < FACE_SURE:
                return Speaker(
                    None, "unknown",
                    f"camera unsure of {face} ({face_note}) and the voice not sure either "
                    f"({mine:.2f}; {top} {top_score:.2f})",
                )
            return Speaker(face, "face", f"only {face} recognised in the kitchen ({face_note}; voice {mine:.2f})")
        return Speaker(face, "face", f"only {face} recognised in the kitchen ({face_note})")

    if len(faces) > 1:
        return Speaker(None, "unknown", f"several people recognised ({', '.join(faces)})")
    if people_in_view and people_in_view > 1:
        return Speaker(None, "unknown", "more than one person in view")
    return Speaker(None, "unknown", "nobody recognised")


def at_station(heard: Speaker, default: str, where: str) -> Speaker:
    """Who is talking at a station with a default speaker (stations.yaml
    `speaker`): that person, unless the voice is confidently somebody else
    and does not sound like them.

    Scoring higher for somebody else is not enough while the voice still
    passes for the default person. Alex's profile was learnt on the
    kitchen Echo; on the S9 in his bedroom (2026-10-31) he scored 0.67-0.75
    for himself and 0.82-0.86 for Nonno, and was called Bruno in his own
    room.

    Nor is merely failing to pass for them: on 2026-11-08 two short turns of
    his there scored 0.60 for himself and 0.68-0.75 for Nonno, the model was
    told Bruno was speaking, and it answered him in Italian as Nonno. The
    other voice has to be one the station is sure of."""
    if heard.source == "voice" and heard.label and heard.label != default:
        scores = heard.scores or {}
        own = scores.get(default)
        if own is None or (own < ACCEPT and scores.get(heard.label, 0.0) >= STATION_OVERRIDE):
            return heard
        return Speaker(default, "station",
                       f"whoever talks at {where}; voice nearer {heard.label}, "
                       f"but still {own:.2f} for {default}", heard.scores)
    return Speaker(default, "station", f"whoever talks at {where}", heard.scores)


def levels(pcm: bytes, before: bytes, rate: int) -> dict:
    """How loud a turn arrived, against the room just before it, in dBFS.

    Measured over 20 ms frames: the turn's 90th percentile (its speech, not
    its pauses), its peak sample, and the 20th percentile of what came
    before (the room). The turn itself stands in when nothing came before.
    """
    def frames_db(raw: bytes) -> np.ndarray:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        size = max(1, rate // 50)
        count = len(x) // size
        if not count:
            return np.array([])
        rms = np.sqrt(np.mean(x[: count * size].reshape(count, size) ** 2, axis=1))
        return 20 * np.log10(rms + 1e-9)

    turn = frames_db(pcm)
    room = frames_db(before)
    samples = np.frombuffer(pcm, dtype=np.int16)
    peak = float(np.max(np.abs(samples.astype(np.int32)))) / 32768.0 if len(samples) else 0.0
    return {
        "seconds": round(len(samples) / rate, 2),
        "speech_db": round(float(np.percentile(turn, 90)), 1) if len(turn) else -99.0,
        "peak_db": round(20 * np.log10(peak + 1e-9), 1),
        "room_db": round(float(np.percentile(room if len(room) else turn, 20)), 1) if len(turn) else -99.0,
    }


class VoiceTap(FrameProcessor):
    """Cuts each user turn out of the audio and identifies its speaker.

    Passes every frame through untouched, in both directions; it only listens.
    """

    def __init__(
        self,
        prints: VoicePrints,
        faces: Callable[[], tuple[str, ...]],
        people_in_view: Callable[[], int | None],
        sure_faces: Callable[[], tuple[str, ...]] | None = None,
        on_identified: Callable[[Speaker], Awaitable[None]] | None = None,
        face_scores: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        """`faces` is who was recognised lately, for deciding who is talking;
        `sure_faces` is who is recognised this instant, the stricter evidence
        a voice is only ever learned from; `face_scores` how sure the camera
        was of each of them (Frigate's score), for `resolve`."""
        super().__init__()
        self._prints = prints
        self._faces = faces
        self._face_scores = face_scores or dict
        self._sure_faces = sure_faces or faces
        self._people_in_view = people_in_view
        self._on_identified = on_identified
        self._audio: deque[tuple[float, bytes]] = deque()
        self._rate = 16000
        self._started_at: float | None = None
        self._pending: asyncio.Task | None = None
        self._last: tuple[float, Speaker] | None = None
        self._turn: dict | None = None
        self._history: deque[Turn] = deque(maxlen=8)
        self._ended: Turn | None = None
        self._lesson: Lesson | None = None
        self._lesson_timer: asyncio.Task | None = None
        self._lesson_report: dict | None = None
        self._disabled = not MODEL.exists()
        if self._disabled:
            logger.warning(f"voice identification off: no model at {MODEL}")

    # -- what the rest of the agent asks --------------------------------------

    async def speaker(self, wait: float = 2.0) -> Speaker:
        """Who spoke last, waiting briefly for a turn still being identified.

        A tool call can arrive while the embedding for the very sentence that
        asked for it is still being computed; answering from the previous
        turn there would be answering for the wrong person.
        """
        if self._pending and not self._pending.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._pending), timeout=wait)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                pass
        if self._last and time.monotonic() - self._last[0] <= FRESH_SECONDS:
            return self._last[1]
        # No usable voice: the camera alone.
        return resolve(None, self._faces(), self._people_in_view(), self._prints, self._face_scores())

    def keep_last_turn(self) -> None:
        """Hand the turn just heard to the blank-turn recorder (blank_audio)."""
        if self._turn:
            meta = {k: v for k, v in self._turn.items() if k not in ("pcm", "rate")}
            blank_audio.keep(self._turn["pcm"], self._turn["rate"], meta)

    def claim_turns(self, since: float, until: float) -> list[Turn]:
        """The turns that ended between two monotonic times and no transcript
        line has taken yet; from now on they are that line's."""
        turns = [t for t in self._history
                 if not t.claimed and not t.faint and t.pcm and since <= t.at <= until]
        for t in turns:
            t.claimed = True
        return turns

    def faint(self) -> bool:
        """Whether the last turn heard, just now, was too faint to be anybody
        talking (FAINT_TURN), so whatever was made of it is not to be acted on."""
        last = self._ended
        return last is not None and last.faint and time.monotonic() - last.at <= FAINT_SECONDS

    def forget_turns(self) -> None:
        """A new conversation starts with nobody identified yet."""
        self._last = None
        self._turn = None
        self._ended = None
        self._audio.clear()
        self._started_at = None
        self._history.clear()
        if self._lesson:
            old, self._lesson = self._lesson, None
            if self._lesson_timer:
                self._lesson_timer.cancel()
                self._lesson_timer = None
            asyncio.create_task(self.finish_lesson(old))

    # -- teaching by voice ----------------------------------------------------

    def start_lesson(
        self,
        person: str,
        teacher: str,
        start_over: bool = False,
        on_over: Callable[[dict], Awaitable[None]] | None = None,
        language: str | None = None,
    ) -> dict:
        """Learn the next few sentences as `person`'s voice, vouched for by
        `teacher`, whose own voice is what has to be kept out of it; when they
        are the same person, the teacher's own voice.

        With `language` ("it" or "en") the person reads sentences given one
        at a time (`next_sentence`) instead of just talking."""
        if self._disabled:
            return {"error": "Voice recognition is not running, so I cannot learn voices."}
        if person != teacher and self._prints.samples(teacher) < MIN_SAMPLES:
            return {
                "error": "I do not know the teacher's own voice well enough yet to keep it out "
                "of the lesson. It builds up as they talk to me."
            }
        if language and language not in PROMPTS:
            return {"error": f"I only have sentences in {' and '.join(PROMPTS)}."}
        if self._lesson and self._lesson.person != person:
            old, self._lesson = self._lesson, None
            asyncio.create_task(self.finish_lesson(old))
        if not self._lesson:
            self._lesson = Lesson(person, teacher, start_over, on_over)
        lesson = self._lesson
        if language and language != lesson.language:
            lesson.language = language
            lesson.sentences = tuple(random.sample(PROMPTS[language], len(PROMPTS[language])))
            lesson.at = lesson.tries = 0
            lesson.heard.clear()
        lesson.asked_at = time.monotonic()
        self._restart_lesson_timer()
        logger.info(
            f"voice: lesson for {person}, taught by {teacher}"
            f"{' (starting over)' if start_over else ''}{f', reading in {language}' if language else ''}"
        )
        result = {
            "person": person,
            "samples_before": 0 if start_over else self._prints.samples(person),
            "sentences_wanted": LESSON_TARGET,
            "minutes": LESSON_SECONDS // 60,
        }
        if lesson.language:
            result.update(self._reading(lesson))
        return result

    def _reading(self, lesson: Lesson) -> dict:
        return {
            "read_this": lesson.sentence, "number": len(lesson.samples) + 1,
            "of": LESSON_TARGET, "language": lesson.language,
        }

    def _restart_lesson_timer(self) -> None:
        if self._lesson_timer:
            self._lesson_timer.cancel()
        self._lesson_timer = asyncio.create_task(self._expire_lesson())

    async def next_sentence(self, read_it: bool = True) -> dict:
        """After a sentence was read: keep the reading, or not, and give the
        next one. `read_it` is the model's word that what it heard was the
        sentence, and not a question, a cough or the television.

        The reading kept is the longest heard since the sentence was given;
        anything else said meanwhile ("like this?") is shorter."""
        lesson = self._lesson
        if lesson is None:
            return self._lesson_report or {"error": "No voice lesson is running."}
        if not lesson.language:
            return {"error": "This lesson has no sentences to read; just let them talk, then finish it."}
        await self._settle()
        heard, lesson.heard = lesson.heard, []
        again = False
        if not read_it:
            last, again = "not used: what they said was not the sentence", True
        elif not heard:
            last, again = "nothing long enough was heard", True
        else:
            _seconds, vector, why = max(heard, key=lambda h: h[0])
            if why:
                lesson.refused.append(why)
                last = f"left out: it {why}"
            else:
                lesson.samples.append(vector)
                last = "kept"
            logger.info(f"voice: lesson for {lesson.person}, sentence {lesson.at + 1}: {last}")
        lesson.tries += 1
        if not again or lesson.tries >= SENTENCE_TRIES:
            lesson.at += 1
            lesson.tries = 0
        if len(lesson.samples) >= LESSON_TARGET or lesson.sentence is None:
            return {"last": last, "done": True, **await self.finish_lesson()}
        lesson.asked_at = time.monotonic()
        self._restart_lesson_timer()
        return {"last": last, "same_sentence_again": again and lesson.tries > 0, **self._reading(lesson)}

    async def _settle(self, wait: float = 3.0) -> None:
        """Let the sentence just read finish being heard and identified: the
        model can answer it before the house's own detector closes the turn."""
        deadline = time.monotonic() + wait
        while self._started_at is not None and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if self._pending and not self._pending.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._pending), timeout=max(0.2, deadline - time.monotonic()))
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                pass

    async def _expire_lesson(self) -> None:
        await asyncio.sleep(LESSON_SECONDS)
        await self.finish_lesson()

    def _teach(self, vector: np.ndarray, match: Match, at: float = 0.0, seconds: float = 0.0) -> bool:
        """One lesson sentence: kept, or refused with the reason. True once
        the lesson has enough. In a reading lesson it is only held, for
        `next_sentence`, and only if it was said after the sentence was
        given: the request that started the lesson is not a reading."""
        lesson = self._lesson
        if lesson.language and at < lesson.asked_at:
            return False
        why = self._vet(lesson, vector, match)
        if lesson.language:
            lesson.heard.append((seconds, vector, why))
            logger.info(f"voice: lesson for {lesson.person} heard {seconds:.1f}s{f', which {why}' if why else ''}")
            return False
        if why:
            lesson.refused.append(why)
            logger.info(f"voice: lesson for {lesson.person} refused a sentence: {why}")
            return False
        lesson.samples.append(vector)
        logger.info(f"voice: lesson for {lesson.person} kept a sentence ({len(lesson.samples)})")
        return len(lesson.samples) >= LESSON_TARGET

    def _vet(self, lesson: Lesson, vector: np.ndarray, match: Match) -> str | None:
        """Why a sentence cannot be the lesson's, or None if it can."""
        scores = match.scores
        teacher = scores.get(lesson.teacher)
        if lesson.samples:
            centre = np.mean(lesson.samples, axis=0)
            own = float(centre / (np.linalg.norm(centre) + 1e-9) @ vector)
        elif not lesson.start_over and (centre := self._prints.centroid(lesson.person)) is not None:
            own = float(centre @ vector)
        else:
            own = None

        if lesson.own:
            # No teacher's voice to keep out: the same voice throughout, not
            # positively somebody other than him, and not nearer anyone else
            # heard through this same microphone. Through another one it
            # proves nothing: on the S9 Alex scored higher for Nonno's
            # kitchen profile than for his own.
            if own is not None and lesson.samples and own < ACCEPT:
                return f"sounded unlike the rest of the lesson ({own:.2f})"
            if own is not None and not lesson.samples and own < REJECT:
                return f"did not sound like {lesson.person} ({own:.2f})"
            # Against his profile as the lesson would leave it: a lesson's
            # first sentences alone are too few to stand for anybody.
            mine = self._own_after(lesson, lesson.samples)
            mine = float(mine @ vector) if mine is not None else own
            for other, score in scores.items():
                if other == lesson.person or not self._prints.heard_here(other):
                    continue
                if match.label == other or (mine is not None and score > mine):
                    return f"sounded like {other}"
            return None

        why = None
        if teacher is not None and teacher >= LIKE_TEACHER:
            why = f"sounded like {lesson.teacher} ({teacher:.2f})"
        elif own is not None and teacher is not None and teacher > own:
            why = f"sounded more like {lesson.teacher} than {lesson.person}"
        else:
            for other, score in scores.items():
                if other in (lesson.person, lesson.teacher):
                    continue
                if match.label == other or (own is not None and score > own):
                    why = f"sounded like {other}"
                    break
        return why

    async def finish_lesson(self, lesson: Lesson | None = None) -> dict:
        """Commit what the lesson gathered, unless it was the teacher's voice.
        Without `lesson`, the one running now."""
        if lesson is None:
            lesson, self._lesson = self._lesson, None
            if lesson is None:
                return self._lesson_report or {"error": "No voice lesson is running."}
            if self._lesson_timer and self._lesson_timer is not asyncio.current_task():
                self._lesson_timer.cancel()
            self._lesson_timer = None

        report: dict = {"person": lesson.person, "teacher": lesson.teacher, "learned": 0}
        samples = self._separable(lesson)
        dropped = len(lesson.samples) - len(samples)
        if dropped:
            lesson.refused += [f"too close to another voice to tell apart"] * dropped
        if lesson.refused:
            report["refused"] = len(lesson.refused)
            report["why_refused"] = sorted(set(lesson.refused))
        teacher = self._prints.centroid(lesson.teacher)
        if len(samples) >= 2:
            centre = np.mean(samples, axis=0)
            centre /= np.linalg.norm(centre) + 1e-9
            closeness = float(centre @ teacher) if teacher is not None and not lesson.own else 0.0
            current = self._prints.stored().get(lesson.person)
            kept = [] if lesson.start_over or current is None else list(current)
            after = np.vstack(kept + samples)[-MAX_SAMPLES:]
            before = self._prints.mistaken_for(lesson.person)
            worse = {
                other: count for other, count in self._prints.mistaken_for(lesson.person, after).items()
                if count > before.get(other, 0)
            }
            if closeness >= SAME_AS_TEACHER:
                report["discarded"] = f"the sentences, taken together, were {lesson.teacher}'s voice ({closeness:.2f})"
            elif worse:
                other, count = max(worse.items(), key=lambda kv: kv[1])
                report["discarded"] = (
                    f"it would have made me take {other} for {lesson.person} "
                    f"({count} of their {self._prints.samples(other)} samples)"
                )
            else:
                if lesson.start_over:
                    self._prints.forget(lesson.person)
                for vector in samples:
                    count = self._prints.add(lesson.person, vector)
                report.update(learned=len(samples), samples_now=count, in_use=count >= MIN_SAMPLES)
        elif lesson.samples:
            report["discarded"] = (
                f"{lesson.person}'s voice was too close to "
                f"{'someone else' if lesson.own else lesson.teacher + chr(39) + 's or someone else'}'s "
                "for me to tell them apart reliably"
            )
        else:
            report["note"] = "nothing usable was heard"
        self._lesson_report = report
        logger.info(f"voice: lesson over: {report}")
        if lesson.on_over:
            try:
                await lesson.on_over(report)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"voice: lesson report failed: {err}")
        return report

    def _own_after(self, lesson: Lesson, samples: list[np.ndarray]) -> np.ndarray | None:
        """The centre of the learner's profile here with `samples` added,
        when they have one learnt through this microphone to add to."""
        if lesson.start_over or not self._prints.heard_here(lesson.person):
            return None
        stack = [*self._prints.stored()[lesson.person], *samples]
        centre = np.mean(stack, axis=0)
        return centre / (np.linalg.norm(centre) + 1e-9)

    def _separable(self, lesson: Lesson) -> list[np.ndarray]:
        """The lesson's sentences that would actually be told apart afterwards.

        Each must sound more like the rest of the lesson than like any other
        profile, by the lead `match` itself demands; a sentence that does not
        is dropped and the rest judged again without it. Judged against the
        others only (leave one out), or every sentence would vouch for itself.
        This is what catches a lesson that was the teacher all along: the
        first sentence has nothing to be compared with while it is heard.

        A lesson in one's own voice is told apart only from voices heard
        through the same microphone, and must at least pass for the rest of
        itself.
        """
        others = {
            label: centre
            for label in self._prints.load()
            if label != lesson.person and (centre := self._prints.centroid(label)) is not None
            and (not lesson.own or self._prints.heard_here(label))
        }
        kept = list(lesson.samples)
        while len(kept) >= 2:
            worst, worst_lead = None, None
            for i, vector in enumerate(kept):
                others_kept = [v for j, v in enumerate(kept) if j != i]
                rest = self._own_after(lesson, others_kept) if lesson.own else None
                if rest is None:
                    rest = np.mean(others_kept, axis=0)
                own = float(rest / (np.linalg.norm(rest) + 1e-9) @ vector)
                rival = max((float(c @ vector) for c in others.values()), default=-1.0)
                if lesson.own:
                    rival = max(rival, ACCEPT - MARGIN)
                lead = own - rival
                if worst_lead is None or lead < worst_lead:
                    worst, worst_lead = i, lead
            if worst_lead >= MARGIN:
                break
            kept.pop(worst)
        return kept if len(kept) >= 2 else []

    async def correct(
        self,
        person: str,
        teacher: str,
        on_done: Callable[[dict], Awaitable[None]] | None = None,
    ) -> dict:
        """"That was Nonno talking": the sentence before this one becomes a
        sample of `person`, and leaves whichever profile it went into."""
        if self._disabled:
            return {"error": "Voice recognition is not running."}
        if self._pending and not self._pending.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._pending), timeout=2.0)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                pass
        # The newest turn is the correction itself.
        turns = list(self._history)
        if len(turns) < 2 or time.monotonic() - turns[-2].at > CORRECT_SECONDS:
            return {"error": "I have no recent sentence before this one to learn from."}
        turn = turns[-2]
        if turn.vector is None:
            return {"error": "That sentence was too short to learn a voice from."}
        if turn.learned == person:
            return {"person": person, "note": "That sentence is already part of their voice."}
        if person != teacher:
            mine = self._prints.match(turn.vector).scores.get(teacher)
            if mine is not None and mine >= LIKE_TEACHER:
                return {"refused": True, "reason": f"That sentence sounded like {teacher}'s own voice ({mine:.2f})."}
        moved_from = turn.learned if turn.learned and self._prints.remove(turn.learned, turn.vector) else None
        count = self._prints.add(person, turn.vector)
        report = {
            "person": person, "teacher": teacher, "was_taken_for": turn.label,
            "moved_from": moved_from, "samples_now": count, "in_use": count >= MIN_SAMPLES,
        }
        turn.learned = turn.label = person
        logger.info(f"voice: corrected: {report}")
        if on_done:
            try:
                await on_done(report)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"voice: correction report failed: {err}")
        return report

    # -- the frame path -------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        # On Gemini the turns come from the bot's own detector, since the model
        # sends none. Alex chose on 2026-10-30 to have voices identified at
        # both stations, the bedroom included (see `at_station`). Every turn
        # is measured, identification or not, for `faint`.
        now = time.monotonic()
        if isinstance(frame, InputAudioRawFrame):
            self._rate = frame.sample_rate
            self._audio.append((now, frame.audio))
            while self._audio and now - self._audio[0][0] > MAX_SECONDS + LEAD_SECONDS:
                self._audio.popleft()
        elif isinstance(frame, STARTED):
            # The frame travels both ways; the first sighting is the one.
            if self._started_at is None:
                self._started_at = now - LEAD_SECONDS
        elif isinstance(frame, STOPPED) and self._started_at is not None:
            start, self._started_at = self._started_at, None
            chunks = [audio for at, audio in self._audio if at >= start]
            if chunks:
                pcm = b"".join(chunks)
                before = b"".join(audio for at, audio in self._audio if at < start)
                self._turn = {"pcm": pcm, "rate": self._rate, **levels(pcm, before, self._rate)}
                faint = self._turn["speech_db"] < FAINT_TURN
                logger.info(
                    f"turn level: {self._turn['speech_db']:.0f} dBFS at its loudest, peak "
                    f"{self._turn['peak_db']:.0f}, room {self._turn['room_db']:.0f} dBFS "
                    f"({self._turn['seconds']:.1f}s)"
                    + (" — too faint to be anybody talking" if faint else "")
                )
                # Recorded here, in order, short or not: "that was Nonno"
                # is itself a turn, and must not be mistaken for the one
                # it corrects just because it was too short to embed.
                turn = self._ended = Turn(now, pcm=pcm, rate=self._rate, faint=faint)
                self._history.append(turn)
                if not self._disabled and not faint:
                    self._pending = asyncio.create_task(self._identify(pcm, self._rate, turn))
        await self.push_frame(frame, direction)

    async def _identify(self, pcm: bytes, rate: int, turn: Turn | None = None) -> None:
        turn = turn or Turn(time.monotonic())
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        seconds = len(audio) / rate
        faces = self._faces()
        sure = self._sure_faces()
        in_view = self._people_in_view()
        if seconds < MIN_SECONDS:
            return
        try:
            vector = await self._prints.embed(audio, rate)
        except Exception as err:  # noqa: BLE001
            logger.warning(f"voice identification failed: {err}")
            self._disabled = True
            return
        match = self._prints.match(vector)
        speaker = resolve(match, faces, in_view, self._prints, self._face_scores())
        self._last = (time.monotonic(), speaker)
        if self._turn and self._turn["pcm"] is pcm:
            self._turn["voice_scores"] = {k: round(v, 2) for k, v in match.scores.items()}
            self._turn["speaker"] = speaker.label
        scores = ", ".join(f"{k} {v:.2f}" for k, v in match.scores.items()) or "no profiles yet"
        logger.info(
            f"speaker: {speaker.label or 'unknown'} by {speaker.source} "
            f"({speaker.detail}; {seconds:.1f}s; voice scores: {scores})"
        )
        turn.vector, turn.label, turn.scores = vector, speaker.label, match.scores
        # During a lesson the camera does not teach: the sentences are the
        # lesson's, and a face in view is exactly how Rosa once learnt
        # Alex's voice.
        if self._lesson:
            if self._teach(vector, match, turn.at, seconds):
                await self.finish_lesson()
        elif LEARN:
            turn.learned = self._learn(vector, sure, in_view, match)
        if self._on_identified:
            try:
                await self._on_identified(speaker)
            except Exception as err:  # noqa: BLE001
                logger.debug(f"speaker callback failed: {err}")

    def _learn(
        self, vector: np.ndarray, faces: tuple[str, ...], in_view: int | None, match: Match
    ) -> str | None:
        """Add the sample to a profile when the camera is sure whose it is.
        Returns whose profile it went into."""
        if len(faces) != 1 or (in_view is not None and in_view > 1):
            return None
        label = faces[0]
        have = self._prints.samples(label)
        if have >= MIN_SAMPLES:
            mine = match.scores.get(label)
            # Too unlike an established profile to be the same person: more
            # likely the television, or someone the camera has not seen.
            if mine is not None and mine < ACCEPT - 0.15:
                logger.info(f"voice: not learning from this turn for {label} ({mine:.2f} is too unlike)")
                return
            # Too like somebody else's profile.
            others = [s for k, s in match.scores.items() if k != label]
            if others and mine is not None and max(others) > mine:
                logger.info(f"voice: not learning for {label}; it sounds more like someone else")
                return
        count = self._prints.add(label, vector)
        if count in (1, MIN_SAMPLES, MATURE) or count % 10 == 0:
            logger.info(f"voice: learned a sample for {label} ({count} now)")
        return label
