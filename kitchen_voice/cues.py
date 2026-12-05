"""A word from Iris while a slow tool runs, so a long wait is not silence.

While a tool runs the realtime model is waiting on its result and cannot
speak, and asked to say "let me check" first it often does not: in the week
to 2026-11-06 every silence of five seconds or more was a slow tool with
nothing said before it (conversation_report 17 s, ask_hermes up to 14 s).

So the lines are recorded once per voice with Gemini's TTS model, in the same
prebuilt voice she speaks with, and played by the house (bot.hold_on) when a
tool is still running after a moment and she has said nothing since the
question.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

from loguru import logger

from house import secret

DIR = Path(__file__).with_name("cues")
RATE = 24000
MODELS = ("models/gemini-3.8-flash-tts", "models/gemini-2.5-flash-preview-tts")
LINES = {
    "it": ("Un attimo.", "Un momento, controllo.", "Dammi un secondo."),
    "en": ("One moment.", "Let me check.", "Give me a second."),
}
_ITALIAN = re.compile(
    r"\b(che|non|il|la|lo|di|per|sono|come|cosa|quando|dove|perché|mi|ti|ci|è|un|una|"
    r"sì|grazie|ciao|vuoi|puoi|fammi|dimmi|allora|anche|ancora|questo|quello)\b",
    re.IGNORECASE,
)
_ENGLISH = re.compile(
    r"\b(the|is|are|what|how|when|where|why|you|your|i|me|my|it|and|to|of|can|could|"
    r"please|thanks|hello|hi|do|does|did|this|that|has|have)\b",
    re.IGNORECASE,
)
_last: dict[str, int] = {}


def language_of(text: str, otherwise: str = "it") -> str:
    """'it' or 'en', by which language's small words the text has more of."""
    it, en = len(_ITALIAN.findall(text or "")), len(_ENGLISH.findall(text or ""))
    if it == en:
        return otherwise
    return "it" if it > en else "en"


def _path(voice: str, lang: str, i: int) -> Path:
    return DIR / voice / f"{lang}_{i}.pcm"


def _record(voice: str, text: str) -> bytes:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=secret("GOOGLE_API_KEY"))
    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )
    last: Exception | None = None
    for model in MODELS:
        try:
            # The words alone: a style instruction in front was read out too.
            out = client.models.generate_content(model=model, contents=text, config=config)
            return out.candidates[0].content.parts[0].inline_data.data
        except Exception as err:  # noqa: BLE001
            last = err
    raise RuntimeError(f"no TTS model would say {text!r}: {last}")


def ensure(voice: str) -> int:
    """Record whatever lines this voice is missing. Returns how many were made."""
    made = 0
    for lang, lines in LINES.items():
        for i, text in enumerate(lines):
            path = _path(voice, lang, i)
            if path.exists():
                continue
            try:
                pcm = _record(voice, text)
            except Exception as err:  # noqa: BLE001
                logger.warning(f"cues: could not record {text!r} in {voice}: {err}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pcm)
            made += 1
    if made:
        logger.info(f"cues: recorded {made} lines in {voice}")
    return made


def pick(voice: str, lang: str) -> bytes | None:
    """One of this voice's lines in that language, not the same one twice running."""
    have = [i for i in range(len(LINES.get(lang, ()))) if _path(voice, lang, i).exists()]
    if not have:
        return None
    key = f"{voice}/{lang}"
    choices = [i for i in have if i != _last.get(key)] or have
    i = random.choice(choices)
    _last[key] = i
    return _path(voice, lang, i).read_bytes()
