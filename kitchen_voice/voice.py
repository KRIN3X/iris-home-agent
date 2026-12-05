#!/usr/bin/env python3
"""Look after the household's voiceprints.

Profiles build themselves from conversations where the camera is sure who is
talking (see speaker.py). This is for looking at them, seeding one on
purpose from a recording, and starting a profile again if it learned from
the wrong voice.

    voice.py status
    voice.py enroll Alex sample1.wav sample2.wav ...   # 16-bit mono WAV, any rate
    voice.py test sample.wav                                # who it sounds like
    voice.py forget "Grandpa"

Names are Frigate's face labels, the same ones people.yaml uses.
"""

from __future__ import annotations

import argparse
import sys
import wave

import numpy as np

import people
from speaker import ACCEPT, MARGIN, MATURE, MIN_SAMPLES, VoicePrints


def _read(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as clip:
        if clip.getsampwidth() != 2:
            raise SystemExit(f"{path}: needs 16-bit PCM")
        rate, channels = clip.getframerate(), clip.getnchannels()
        audio = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio.astype(np.float32) / 32768.0, rate


def status(prints: VoicePrints, _args) -> int:
    profiles = prints.load()
    if not profiles:
        print("No voice profiles yet. They build up as people talk to the kitchen alone.")
        return 0
    for label, samples in sorted(profiles.items()):
        count = len(samples)
        state = "mature" if count >= MATURE else "in use" if count >= MIN_SAMPLES else "learning"
        print(f"  {people.spoken_names((label,))[0]:<12} {count:>3} samples  ({state})")
    print(f"\nA voice is accepted at {ACCEPT:.2f} or above with a {MARGIN:.2f} lead over the next.")
    return 0


def enroll(prints: VoicePrints, args) -> int:
    label = people.label_for(args.name)
    for path in args.wavs:
        audio, rate = _read(path)
        count = prints.add(label, prints.embed_blocking(audio, rate))
        print(f"{path}: added ({count} samples for {label})")
    return 0


def test(prints: VoicePrints, args) -> int:
    audio, rate = _read(args.wav)
    match = prints.match(prints.embed_blocking(audio, rate))
    scores = ", ".join(f"{k} {v:.2f}" for k, v in sorted(match.scores.items(), key=lambda kv: -kv[1]))
    print(f"sounds like: {match.label or 'nobody confidently'}  ({scores or 'no profiles'})")
    return 0


def forget(prints: VoicePrints, args) -> int:
    label = people.label_for(args.name)
    print(f"forgot {label}" if prints.forget(label) else f"there was no profile for {label}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status").set_defaults(func=status)
    add = sub.add_parser("enroll")
    add.add_argument("name")
    add.add_argument("wavs", nargs="+")
    add.set_defaults(func=enroll)
    check = sub.add_parser("test")
    check.add_argument("wav")
    check.set_defaults(func=test)
    drop = sub.add_parser("forget")
    drop.add_argument("name")
    drop.set_defaults(func=forget)
    args = parser.parse_args()
    return args.func(VoicePrints(), args)


if __name__ == "__main__":
    sys.exit(main())
