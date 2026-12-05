#!/usr/bin/env python3
"""The silence timeout must not cut somebody off mid-sentence.

Measured 2026-10-18 17:24:10, on Gemini: the conversation timed out 28 s after
the last words it had registered, while Alex was halfway through "Lo sai
cosa c'è da ricordare per nonno domani?". Gemini sends no user-speaking frames,
so his speech never restarted the clock, and nothing looked at the audio
itself when the clock ran out.

This drives the real `WakeGate` with a fake clock, frame by frame, with a
recorded question turned down to kitchen distance over room noise, and checks
when the gate closes. Then that a transcription reaching `SignOff` restarts the
clock.
"""

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import sys

import numpy as np
from pipecat.frames.frames import InputAudioRawFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

import bot
from test_voice_tap import tts

RATE = 16000
FRAME_SAMPLES = 304  # what the display sends: 608 bytes
FRAME_SECONDS = FRAME_SAMPLES / RATE

passed = failed = 0


def check(what: str, got, want) -> None:
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {what}")
    else:
        failed += 1
        print(f"  FAIL {what}\n       got  {got!r}\n       want {want!r}")


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def monotonic(self) -> float:
        return self.t


clock = Clock()
bot.time = clock  # the gate's only clock


def room(seconds: float, rng=np.random.default_rng(1)) -> np.ndarray:
    """The kitchen with nobody talking: a steady noise floor."""
    return rng.normal(0, 60, int(RATE * seconds)).astype(np.float32)


def voice(text: str) -> np.ndarray:
    """A recorded question as the far microphone hears it: 24 kHz TTS taken
    to 16 kHz, about 20 dB down, over the room."""
    pcm = np.frombuffer(tts("onyx", text), dtype=np.int16).astype(np.float32)
    at16 = np.interp(np.arange(0, len(pcm), 1.5), np.arange(len(pcm)), pcm)
    return at16 * 0.1 + room(len(at16) / RATE)


def frames(audio: np.ndarray):
    pcm = np.clip(audio, -32768, 32767).astype(np.int16).tobytes()
    step = FRAME_SAMPLES * 2
    for i in range(0, len(pcm) - step + 1, step):
        yield InputAudioRawFrame(audio=pcm[i : i + step], sample_rate=RATE, num_channels=1)


async def play(gate: bot.WakeGate, audio: np.ndarray) -> float | None:
    """Feed audio in real-time steps; the clock time the gate closed, if it did."""
    for frame in frames(audio):
        clock.t += FRAME_SECONDS
        await gate.process_frame(frame, FrameDirection.DOWNSTREAM)
        if not gate.awake:
            return clock.t
    return None


def awake_gate(timeout_in: float) -> bot.WakeGate:
    gate = bot.WakeGate(station="kitchen")

    async def swallow(frame, direction) -> None:
        pass

    gate.push_frame = swallow
    gate._wake()
    gate._awake_until = clock.t + timeout_in
    return gate


QUESTION = "Could you set a timer for ten minutes for the pasta, please?"


def recording_gate(timeout_in: float = 60.0) -> tuple[bot.WakeGate, list]:
    """An awake gate that keeps what it pushes, with the clock time."""
    gate = awake_gate(timeout_in)
    pushed: list = []

    async def keep(frame, direction) -> None:
        if not isinstance(frame, InputAudioRawFrame) or isinstance(frame, bot.KeepAliveFrame):
            pushed.append((clock.t, frame))

    gate.push_frame = keep
    return gate, pushed


def turns(pushed: list) -> list:
    return [(round(t, 2), type(f).__name__) for t, f in pushed
            if isinstance(f, (bot.TurnStartedFrame, bot.TurnStoppedFrame))]


async def local_turns(speech: np.ndarray) -> None:
    """Gemini's own detector missed quiet speech from across the kitchen; on
    Gemini the gate's detector now opens and closes the model's turns."""
    print("\nturns by the local detector")
    bot.LOCAL_TURNS = True
    speech_seconds = len(speech) / RATE

    gate, pushed = recording_gate()
    start = clock.t
    await play(gate, np.concatenate([room(1.0), speech, room(3.0)]))
    got = turns(pushed)
    check("a far question opens a turn", bool(got) and got[0][1], "TurnStartedFrame")
    check("and closes it", bool(got) and got[-1][1], "TurnStoppedFrame")
    check("as many closes as opens", sum(n == "TurnStartedFrame" for _, n in got), sum(n == "TurnStoppedFrame" for _, n in got))
    lead = np.argmax(np.abs(speech) > 400) / RATE  # the recording starts with silence
    opened = got[0][0] - (start + 1.0 + lead) if got else None
    check("opening within 0.5 s of the first word", opened is not None and 0 < opened < 0.5, True)
    closed = got[-1][0] - (start + 1.0 + speech_seconds) if got else None
    check(
        "closing within a second of the last",
        closed is not None and 0 < closed < bot.TURN_END + 0.5,
        True,
    )
    check("an answer is then owed", round(gate._answering_until - got[-1][0]) if got else None, round(bot.ANSWER_GRACE))
    check("so the gate waits for it past the timeout", gate.awake, True)
    owed = gate._answering_until
    await play(gate, np.concatenate([speech, room(2.0)]))
    check("more talk without a reply does not push it back", gate._answering_until, owed)
    await gate.process_frame(bot.BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    await play(gate, np.concatenate([speech, room(2.0)]))
    check("after a reply the next question is owed one", gate._answering_until > owed, True)

    gate, pushed = recording_gate()
    await play(gate, room(4.0))
    check("the room alone opens none", turns(pushed), [])
    gate, pushed = recording_gate()
    await play(gate, np.random.default_rng(3).normal(0, 1500, RATE * 3).astype(np.float32))
    check("nor does loud noise", turns(pushed), [])

    # 2026-10-31: Silero heard voice in an empty kitchen, and Gemini made up
    # "I'm going to go to the store" from it. The same words far below any
    # talking in the room, over a quiet room:
    hush = np.random.default_rng(5).normal(0, 3, RATE * 6).astype(np.float32)
    spoken = np.flatnonzero(np.abs(speech) > 400)
    faint = speech[spoken[0]: spoken[-1]] * 0.04
    whisper = hush.copy()
    whisper[RATE: RATE + len(faint)] += faint
    loudest = max(bot.chunk_db(np.clip(whisper[i: i + 512], -32768, 32767).astype(np.int16).tobytes())
                  for i in range(0, len(whisper) - 512, 512))
    check("(the faint voice peaks under the floor)", loudest < bot.TURN_FLOOR, True)
    floor, bot.TURN_FLOOR = bot.TURN_FLOOR, -99.0
    gate, pushed = recording_gate()
    await play(gate, whisper)
    check("(and with no floor it would open a turn)", bool(turns(pushed)), True)
    bot.TURN_FLOOR = floor
    gate, pushed = recording_gate()
    await play(gate, whisper)
    check("a voice too faint to be anybody talking opens no turn", turns(pushed), [])
    far = hush.copy()
    far[RATE: RATE + len(faint)] += faint * 10
    gate, pushed = recording_gate()
    await play(gate, far)
    check("the same words 20 dB up, as from across the kitchen, do", bool(turns(pushed)), True)

    gate, pushed = recording_gate()
    await play(gate, speech[: len(speech) // 2])
    await gate.sleep_now("test")
    got = turns(pushed)
    check("a turn open at the end of the conversation is closed", bool(got) and got[-1][1], "TurnStoppedFrame")
    check("without an answer owed", gate._answering_until, 0.0)
    gate._wake()
    check("and the next conversation starts with no turn open", gate._in_turn, False)

    asleep, pushed = recording_gate()
    await asleep.sleep_now("test")
    pushed.clear()
    await play(asleep, np.concatenate([speech, room(25.0)]))
    check("asleep, nobody's turn is opened", turns(pushed), [])
    check("and the keepalive is marked as such", bool(pushed) and all(isinstance(f, bot.KeepAliveFrame) for _, f in pushed), True)

    tap = bot.VoiceTap(None, faces=lambda: (), people_in_view=lambda: 0)
    async def forward(frame, direction=None) -> None:
        pass
    tap.push_frame = forward
    await tap.process_frame(bot.TurnStartedFrame(), FrameDirection.DOWNSTREAM)
    check("voice identification follows the local turns", tap._started_at is not None, True)

    # 2026-10-30 23:21, bedroom: a 38 s request, with only breaths between its
    # sentences, was cut at AWAKE_SECONDS + OVERTIME after the wake word.
    breath = room(0.3)
    spoken = np.flatnonzero(np.abs(speech) > 400)
    sentence = speech[spoken[0]: spoken[-1]]
    monologue = np.concatenate([np.concatenate([sentence, breath])] * 12)
    long_seconds = len(monologue) / RATE
    gate, pushed = recording_gate(2.0)
    start = clock.t
    closed = await play(gate, monologue)
    check(f"a {long_seconds:.0f} s request is heard to the end", closed, None)
    check("as one turn", sum(n == "TurnStartedFrame" for _, n in turns(pushed)), 1)
    await play(gate, room(2.0))
    check("and is then owed its answer", gate.awake and gate._answering_until > clock.t, True)

    saved = bot.LISTEN_CAP, bot.OVERTIME, bot.AWAKE_SECONDS, bot.ANSWER_GRACE
    bot.LISTEN_CAP, bot.OVERTIME, bot.AWAKE_SECONDS, bot.ANSWER_GRACE = 6.0, 3.0, 2.0, 2.0
    gate, _ = recording_gate(1.0)
    start = clock.t
    closed = await play(gate, monologue)
    check(
        "but a voice that never stops, with her never speaking, still closes it",
        closed is not None and closed - start <= bot.LISTEN_CAP + bot.AWAKE_SECONDS + bot.OVERTIME + 1,
        True,
    )
    bot.LISTEN_CAP, bot.OVERTIME, bot.AWAKE_SECONDS, bot.ANSWER_GRACE = saved

    print("\n'alexa', and then waiting")
    gate, _ = recording_gate()
    check("a wake by the house is not a wake by the word", gate.by_word, False)
    await play(gate, room(3.0))
    check("only the room since: nobody has spoken to her", gate.spoken_to, False)
    check("and she has not spoken", gate.spoke, False)
    await play(gate, np.concatenate([speech, room(1.0)]))
    check("a question counts", gate.spoken_to, True)
    await gate.process_frame(bot.BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
    check("her own speech is noted", gate.spoke, True)
    await gate.sleep_now("test")
    gate._wake()
    check("and both start over with the next conversation", (gate.spoken_to, gate.spoke), (False, False))

    await keepalive_reaches_gemini()
    bot.LOCAL_TURNS = False
    measuring_tap()
    await telling()


async def telling() -> None:
    """Nonno said "prosegui" fifty times in half an hour; once is enough."""
    print("\nkeeping a telling going")
    said: list[bool] = []

    async def go_on(last: bool) -> None:
        said.append(last)

    present, free = [True], [True]
    teller = bot.Teller(go_on, present=lambda: present[0], free=lambda: free[0], pause=0.05)

    async def swallow(frame, direction) -> None:
        pass

    teller.push_frame = swallow
    up, down = FrameDirection.UPSTREAM, FrameDirection.DOWNSTREAM

    async def part_ends(then=None) -> None:
        await teller.process_frame(bot.BotStoppedSpeakingFrame(), up)
        if then:
            await then()
        await asyncio.sleep(0.12)

    await part_ends()
    check("off: a reply ends and nothing follows", said, [])
    teller.start()
    await part_ends()
    check("on: silence in the pause carries her on", said, [False])

    async def speaks() -> None:
        await teller.process_frame(bot.TurnStartedFrame(), down)

    await part_ends(speaks)
    check("somebody talking in the pause has the floor", said, [False])

    async def words() -> None:
        teller.heard()

    await part_ends(words)
    check("and so do words transcribed in it", said, [False])
    free[0] = False
    await part_ends()
    check("not while a tool holds the floor or she is speaking", said, [False])
    free[0] = True
    present[0] = False
    await part_ends()
    check("unseen but just heard: she carries on", (said, teller.on), ([False, False], True))
    for _ in range(bot.TELL_UNSEEN):
        await part_ends()
    check("nobody seen or heard for a while: the telling stops",
          (len(said), teller.on), (bot.TELL_UNSEEN, False))
    present[0] = True

    said.clear()
    teller.start()
    for _ in range(bot.TELL_UNANSWERED):
        await part_ends()
    check(f"{bot.TELL_UNANSWERED} parts with no word: the last one asks, and stops",
          (said.count(False), said[-1], teller.on), (bot.TELL_UNANSWERED - 1, True, False))

    said.clear()
    teller.start()
    for _ in range(bot.TELL_UNANSWERED - 1):
        await part_ends()
    await part_ends(speaks)
    for _ in range(3):
        await part_ends()
    check("an answer starts the count again", (True in said, teller.on), (False, True))
    teller.stop("test")
    said.clear()
    await part_ends()
    check("turned off: nothing follows", said, [])
    for said, on_after in [
        ("Dimmi le notizie di oggi, per favore. Continua pure, ti ascolto.", True),
        ("Va bene.", True),
        ("sì, grazie", True),
        ("Metti un timer di cinque minuti", False),
        ("Sì", False),
        ("Prosegui.", True),
        ("Passa allo sport, vai avanti", True),
        ("Dimmi di più", True),
        ("Che ore sono?", False),
        ("go on", True),
        ("E poi?", True),
        ("Ho detto ma già mi hai detto un brodo e poi il pesce", False),
    ]:
        teller.judge(said)
        check(f"asked {said!r}: the telling is {'on' if on_after else 'off'}", teller.on, on_after)
    teller.stop("test")
    check("the tool is offered", bot.KEEP_TELLING.name, "keep_telling")
    check("and the prompt says not to end a part on a question",
          "never on a question" in bot.SYSTEM_PROMPT_TEMPLATE, True)


def measuring_tap() -> None:
    """Records only while its flag exists, and only once per flag."""
    import tempfile
    import wave as wavefile
    from pathlib import Path

    saved, bot.TAP_DIR = bot.TAP_DIR, Path(tempfile.mkdtemp())
    clock = [1000.0]
    real, bot.time.monotonic = bot.time.monotonic, lambda: clock[0]
    try:
        gate = bot.WakeGate(station="kitchen")
        chunk = bytes(640)
        gate._record(chunk)
        check("no flag, no recording", list(bot.TAP_DIR.glob("*.wav")), [])
        (bot.TAP_DIR / "kitchen.on").touch()
        for _ in range(3):
            clock[0] += 1.0
            gate._record(chunk)
        (bot.TAP_DIR / "kitchen.on").unlink()
        clock[0] += 1.0
        gate._record(chunk)
        files = list(bot.TAP_DIR.glob("kitchen-*.wav"))
        check("the flag records what the wake word hears", len(files), 1)
        with wavefile.open(str(files[0])) as w:
            check("at its rate, until the flag goes", (w.getframerate(), w.getnframes()), (bot.WAKE_RATE, 960))
        (bot.TAP_DIR / "kitchen.on").touch()
        clock[0] += 1.0
        gate._record(chunk)
        clock[0] += bot.TAP_SECONDS + 1
        gate._record(chunk)
        clock[0] += 5.0
        gate._record(chunk)
        check("a forgotten flag stops by itself and does not start again",
              (gate._tap is None, len(list(bot.TAP_DIR.glob("kitchen-*.wav")))), (True, 2))
    finally:
        bot.TAP_DIR, bot.time.monotonic = saved, real


async def keepalive_reaches_gemini() -> None:
    """Gemini only takes audio inside a turn; the keepalive must still go."""

    class Session:
        def __init__(self) -> None:
            self.sent: list = []

        async def send_realtime_input(self, **kw) -> None:
            self.sent.append(next(iter(kw)))

    llm = bot.build_llm()
    check("Gemini's own detector is off", llm._vad_disabled, True)
    llm._session, llm._ready_for_realtime_input = Session(), True
    silence = bytes(3200)
    await llm._send_user_audio(bot.KeepAliveFrame(audio=silence, sample_rate=RATE, num_channels=1))
    check("the keepalive is sent outside a turn", llm._session.sent, ["audio"])
    await llm._send_user_audio(InputAudioRawFrame(audio=silence, sample_rate=RATE, num_channels=1))
    check("other audio outside a turn is only held for pre-roll", llm._session.sent, ["audio"])
    await llm._handle_user_started_speaking(bot.TurnStartedFrame())
    check("a turn opens with activity_start and the pre-roll", llm._session.sent, ["audio", "activity_start", "audio"])
    await llm._handle_user_stopped_speaking(bot.TurnStoppedFrame())
    check("and closes with the house clock, then activity_end", llm._session.sent[-2:], ["text", "activity_end"])
    check("the clock is Turin time, not the model's own", bot.turn_clock().endswith(f"{bot.datetime.now():%H:%M} in Turin now]"), True)


async def main() -> int:
    print("\nthe timeout and a voice")
    speech = voice(QUESTION)
    speech_seconds = len(speech) / RATE

    gate = awake_gate(2.0)
    start = clock.t
    closed = await play(gate, room(6.0))
    check("with nobody talking it closes on time", closed is not None and round(closed - start, 1), 2.0)

    # Without local turns: with them a finished question is owed its answer,
    # which holds the gate open regardless (checked below).
    bot.LOCAL_TURNS = False
    gate = awake_gate(1.0)
    start = clock.t
    closed = await play(gate, np.concatenate([room(0.5), speech, room(4.0)]))
    ended = start + 0.5 + speech_seconds
    check("a sentence running past the timeout is not cut", closed is not None and closed > ended, True)
    check(
        "and it closes within a couple of seconds of the sentence ending",
        closed is not None and closed - ended < bot.VOICE_HOLD + 1.0,
        True,
    )

    bot.OVERTIME = 3.0
    gate = awake_gate(0.5)
    start = clock.t
    closed = await play(gate, np.concatenate([speech] * 4))
    check(
        "a voice that never stops (the television) still closes it, after OVERTIME",
        closed is not None and round(closed - (start + 0.5)) == 3,
        True,
    )
    bot.OVERTIME = 15.0

    gate = awake_gate(0.5)
    start = clock.t
    noise = np.random.default_rng(2).normal(0, 1500, RATE * 4).astype(np.float32)
    closed = await play(gate, noise)
    check("loud noise with no voice in it does not hold it", closed is not None and closed - start < 1.0, True)

    print("\nwords restart the clock")
    gate = awake_gate(1.0)
    words: list = []

    async def nothing(*_a) -> None:
        pass

    sign_off = bot.SignOff(
        on_sign_off=nothing,
        still_open=lambda: gate.awake,
        cancel_reply=nothing,
        on_noise=nothing,
        on_words=lambda: (words.append(1), gate.heard_words()),
    )

    async def forward(frame, direction=None) -> None:
        pass

    sign_off.push_frame = forward
    await sign_off.process_frame(
        TranscriptionFrame(text="Lo sai cosa c'è da ricordare", user_id="", timestamp=""), FrameDirection.UPSTREAM
    )
    check("a transcription reaches the gate", words, [1])
    check("and pushes the timeout back", round(gate._awake_until - clock.t), round(bot.AWAKE_SECONDS))
    await sign_off.process_frame(TranscriptionFrame(text=" ", user_id="", timestamp=""), FrameDirection.UPSTREAM)
    check("a blank one does not", words, [1])

    asleep = bot.WakeGate(station="kitchen")
    asleep.heard_words()
    check("and words never wake a sleeping gate", asleep.awake, False)

    await local_turns(speech)

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
