"""The portal's own settings, kept in settings.json beside this file.

Every field has a default and a check, so a hand-edited file with a typo
falls back to the default for that field instead of taking the portal down.
Two fields are not the portal's: `voice_provider` is the one word in
kitchen_voice/voice_model, which the live agent reads when it starts, and
`answer_alexa` is whether "alexa" is in kitchen_voice/wake_words, which every
station re-reads within seconds. `wake_tuning` is kitchen_voice/wake_tuning.json,
each station's wake word threshold, re-read the same way.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import yaml

import config
from house import GEMINI_VOICES, VOICE_SWITCH, gemini_voice

HERE = Path(__file__).resolve().parent
PATH = HERE / "settings.json"
VOICE_MODEL = config.data("voice_model")
WAKE_WORDS = config.data("wake_words")
GEMINI_VOICE = config.data("gemini_voice")
VOICE_SAMPLES = Path.home() / "voice_samples"
OLD_NAME = "alexa"

THEMES = ("teal", "amber", "rose", "mono")
LANGUAGES = ("auto", "en", "it")
PROVIDERS = ("gemini", "openai")

DEFAULTS: dict = {
    # Who is typing. Iris applies that person's rights (access.yaml) and
    # private notes, exactly as if they had been recognised at a station.
    "operator": "",
    # The room Iris takes the portal to be in: what "here" and "the TV" mean.
    "room": "bedroom",
    "language": "auto",
    "provider": "gemini",
    "gemini_model": "gemini-flash-latest",
    "openai_model": "gpt-5.4-mini",
    # Off: tools that only read run, tools that change something are refused
    # and the refusal is shown. On: Iris may act on the house from here.
    "actions": False,
    "max_rounds": 6,
    "history_days": 7,
    "history_iris": True,
    "history_errands": True,
    "history_events": True,
    "theme": "teal",
    "texture": True,
    "terminal_art": True,
    "animate": True,
    "poll_seconds": 15,
}

_lock = threading.Lock()


def _owner() -> str:
    try:
        return str((yaml.safe_load(config.file("access.yaml").read_text()) or {}).get("owner") or "")
    except Exception:  # noqa: BLE001
        return ""


def _people() -> list[str]:
    try:
        raw = yaml.safe_load(config.file("people.yaml").read_text()) or {}
        return [str(k) for k in raw] or [_owner()]
    except Exception:  # noqa: BLE001
        return [_owner()]


def _rooms() -> dict[str, str]:
    try:
        raw = yaml.safe_load(config.file("access.yaml").read_text()) or {}
        return {str(k): str(v) for k, v in (raw.get("room_names") or {}).items()}
    except Exception:  # noqa: BLE001
        return {"kitchen": "the kitchen"}


def choices() -> dict:
    return {
        "operator": _people(),
        "room": _rooms(),
        "language": list(LANGUAGES),
        "provider": list(PROVIDERS),
        "theme": list(THEMES),
        "voice_provider": list(PROVIDERS),
        "gemini_voice": list(GEMINI_VOICES),
        "voice_samples": [v for v in GEMINI_VOICES if (VOICE_SAMPLES / f"{v}.wav").is_file()],
    }


def _valid(key: str, value, options: dict):
    default = DEFAULTS[key]
    if key in ("operator",):
        return value if value in options["operator"] else _owner()
    if key == "room":
        return value if value in options["room"] else default
    if key in ("language", "provider", "theme"):
        return value if value in options[key] else default
    if isinstance(default, bool):
        return bool(value) if isinstance(value, bool) else default
    if isinstance(default, int):
        limits = {"max_rounds": (1, 12), "history_days": (1, 90), "poll_seconds": (5, 300)}
        lo, hi = limits[key]
        try:
            return min(hi, max(lo, int(value)))
        except (TypeError, ValueError):
            return default
    if isinstance(default, str):
        value = str(value or "").strip()
        return value[:80] if value else default
    return default


def voice_provider() -> str:
    try:
        return VOICE_MODEL.read_text().strip().lower() or "openai"
    except FileNotFoundError:
        return "openai"


def load() -> dict:
    options = choices()
    try:
        raw = json.loads(PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        raw = {}
    out = {key: _valid(key, raw.get(key, DEFAULTS[key]), options) for key in DEFAULTS}
    out["voice_provider"] = voice_provider()
    from house import wake_words

    out["wake_words"] = list(wake_words())
    out["answer_alexa"] = OLD_NAME in out["wake_words"]
    out["wake_tuning"] = wake_tuning()
    out["gemini_voice"] = gemini_voice()
    out["voice_switch"] = voice_switch()
    return out


def voice_switch() -> dict:
    """What kitchen-voice is speaking with and what it waits for before it
    restarts onto the chosen voice; written by it (bot.watch_voice_choice)."""
    try:
        return json.loads(VOICE_SWITCH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _answer_alexa(on: bool) -> None:
    """Adds or removes "alexa", never leaving the house with no wake word."""
    from house import wake_words

    words = [w for w in wake_words() if w != OLD_NAME]
    if on:
        words.append(OLD_NAME)
    if words:
        WAKE_WORDS.write_text(",".join(words) + "\n")


def wake_tuning() -> dict:
    from house import WAKE_DEFAULTS, wake_tuning as tuned

    return {sid: {**tuned(sid), "default": dict(default)} for sid, default in WAKE_DEFAULTS.items()}


def _wake_tuning(changes: dict) -> None:
    """Writes kitchen_voice/wake_tuning.json; each station reconnects to
    openWakeWord with it within seconds, between conversations. A value back
    at its default is left out, so a later change of default reaches it."""
    from house import WAKE_DEFAULTS, WAKE_LIMITS, WAKE_TUNING
    from house import wake_tuning as tuned

    out = {}
    for sid, default in WAKE_DEFAULTS.items():
        chosen = {**tuned(sid), **(changes.get(sid) or {})}
        for key, (lo, hi) in WAKE_LIMITS.items():
            try:
                value = min(hi, max(lo, float(chosen[key])))
            except (TypeError, ValueError):
                value = default[key]
            value = round(value, 2) if key == "threshold" else int(round(value))
            if value != default[key]:
                out.setdefault(sid, {})[key] = value
    tmp = WAKE_TUNING.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(WAKE_TUNING)


def save(changes: dict) -> dict:
    with _lock:
        current = load()
        options = choices()
        for key, value in changes.items():
            if key in DEFAULTS:
                current[key] = _valid(key, value, options)
        provider = changes.get("voice_provider")
        if provider in PROVIDERS and provider != voice_provider():
            VOICE_MODEL.write_text(provider + "\n")
        if isinstance(changes.get("answer_alexa"), bool):
            _answer_alexa(changes["answer_alexa"])
        if isinstance(changes.get("wake_tuning"), dict):
            _wake_tuning(changes["wake_tuning"])
        voice = changes.get("gemini_voice")
        if voice in GEMINI_VOICES and voice != gemini_voice():
            GEMINI_VOICE.write_text(voice + "\n")
        stored = {k: current[k] for k in DEFAULTS}
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(stored, indent=2) + "\n")
        tmp.replace(PATH)
    return load()
