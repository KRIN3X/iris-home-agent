#!/usr/bin/env python3
"""Does saying "that's it" actually end the conversation?

The model's `end_conversation` tool is the primary route now, since it hears
the audio while everything here only ever sees the transcript. What this file
covers is the fallback behind it, which has to catch what the model misses
without trampling what it catches.

Two separate things can break that, and the first one broke it twice:

1. **Where `SignOff` sits.** The realtime service pushes `TranscriptionFrame`
   UPSTREAM, and the user context aggregator *consumes* it rather than passing
   it on. So there is exactly one position that works — immediately before the
   model — and no amount of correct phrase matching helps from anywhere else.
   Both wrong placements failed silently: zero matches, no errors, including on
   a bare "Bye" that is literally in the phrase list.

2. **The phrases.** Nobody says "that's it" on its own; the real transcript was
   "All right, that's it."

The first half of this file tests placement with a real pipeline, because that
is the part that reading the code twice failed to get right. The second half
tests the matcher against transcripts the device actually produced.

    ./.venv/bin/python test_sign_off.py
"""

from __future__ import annotations

import os

os.environ["IRIS_CONFIG"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.example")

import asyncio
import sys

from pipecat.frames.frames import StartFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.time import time_now_iso8601

from bot import BACKSTOP_DELAY, FRAGMENT_GAP, SignOff, is_sign_off

SPOKEN = "All right, that's it."
IGNORED = "what's the temperature"


class FakeModel(FrameProcessor):
    """Stands in for the realtime service.

    The one behaviour that matters here is the direction: transcriptions go
    UPSTREAM, back towards the microphone.
    """

    def __init__(self, texts: tuple[str, ...], gap: float) -> None:
        super().__init__()
        self._texts = texts
        self._gap = gap

    async def process_frame(self, frame, direction) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.create_task(self._speak())

    async def _speak(self) -> None:
        # Spaced like real turns, by default. Back to back, the interruption a
        # blank turn raises flushes the transcriptions still queued behind it.
        for text in self._texts:
            await self.push_frame(
                TranscriptionFrame(text, "", time_now_iso8601()),
                FrameDirection.UPSTREAM,
            )
            await asyncio.sleep(self._gap)


# Far enough apart to be separate turns rather than pieces of one.
TURN_GAP = FRAGMENT_GAP + 0.1


async def run_pipeline(
    still_open: bool,
    texts: tuple[str, ...] = (SPOKEN, IGNORED),
    blanks: list | None = None,
    gap: float = TURN_GAP,
    judge=None,
    reply_takes: float | None = None,
    wait: float = 0.0,
) -> tuple[list[str], int, int]:
    """Drive a real pipeline and report which farewells the fallback acted on,
    how many times it told the model to abandon its reply, and how many times
    it closed the conversation as noise."""
    caught: list[str] = []
    cancels = 0
    noise = 0

    async def on_sign_off(text: str) -> None:
        caught.append(text)

    async def cancel_reply() -> None:
        nonlocal cancels
        cancels += 1

    async def on_noise() -> None:
        nonlocal noise
        noise += 1

    async def close_after_reply(why: str) -> None:
        await asyncio.sleep(reply_takes)
        caught.append(why)

    task = PipelineTask(
        Pipeline([
            SignOff(
                on_sign_off=on_sign_off,
                still_open=lambda: still_open,
                cancel_reply=cancel_reply,
                on_noise=on_noise,
                on_blank=(lambda: blanks.append(1)) if blanks is not None else None,
                judge=judge,
                last_reply=lambda: "Ti è piaciuto il quiz?",
                close_after_reply=close_after_reply if reply_takes is not None else None,
            ),
            FakeModel(texts, gap),
        ]),
        idle_timeout_secs=None,
    )
    run = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    await asyncio.sleep(len(texts) * gap + BACKSTOP_DELAY + 0.5 + wait)
    await task.stop_when_done()
    try:
        await asyncio.wait_for(run, 5)
    except asyncio.TimeoutError:
        await task.cancel()
    return caught, cancels, noise


async def check_placement() -> bool:
    """The frame has to reach the processor at all — it twice did not.

    Acting must also cancel the reply on the model's side: interrupting alone
    left it streaming, and her talking on after a farewell was the result.
    """
    caught, cancels, _ = await run_pipeline(still_open=True)
    ok = caught == [SPOKEN] and cancels == 1
    print(f"placement: {'PASS' if ok else 'FAIL'} — caught {caught}, cancelled {cancels}")
    return ok


async def check_backstop_defers() -> bool:
    """And it must stand down when the model's tool got there first.

    Otherwise the two routes race, and the phrase list cuts off the clean
    "Bye." that calling end_conversation was supposed to buy.
    """
    caught, cancels, _ = await run_pipeline(still_open=False)
    ok = caught == [] and cancels == 0
    print(f"deferral:  {'PASS' if ok else 'FAIL'} — acted on {caught}, cancelled {cancels}")
    return ok


async def check_noise_closes() -> bool:
    """Blank turns in a row are music or television, and must end the
    conversation; words in between mean somebody is there, and must not."""
    _, cancels, noise = await run_pipeline(still_open=True, texts=("", ""))
    closed = cancels == 2 and noise == 1
    blanks: list = []
    _, cancels, interleaved = await run_pipeline(still_open=True, texts=("", IGNORED, ""), blanks=blanks)
    kept = cancels == 2 and interleaved == 0
    # Each blank, and only a blank, is offered to the diagnosis recorder.
    recorded = len(blanks) == 2
    ok = closed and kept and recorded
    print(f"noise:     {'PASS' if ok else 'FAIL'} — two blanks closed {noise}, "
          f"blank/words/blank closed {interleaved}, blanks offered for keeping {len(blanks)}")
    return ok


async def check_fragments() -> bool:
    """Gemini transcribes one turn in pieces. A request that ends in thanks
    must not be closed on the thanks, nor one that starts with it; a farewell
    in pieces is still a farewell."""
    piece = 0.01
    tail, tail_cancels, _ = await run_pipeline(
        still_open=True, texts=("Metti un timer di 20 minuti per il sugo.", " Grazie."), gap=piece)
    head, head_cancels, _ = await run_pipeline(
        still_open=True, texts=("Grazie,", " metti un timer per il sugo."), gap=piece)
    bye, _, _ = await run_pipeline(still_open=True, texts=("Ok,", " grazie, ciao."), gap=piece)
    ok = tail == [] and tail_cancels == 0 and head == [] and head_cancels == 0 and bye == ["Ok, grazie, ciao."]
    print(f"fragments: {'PASS' if ok else 'FAIL'} — request then thanks {tail}, "
          f"thanks then request {head}, farewell in pieces {bye}")
    return ok


async def check_judge() -> bool:
    """A goodbye the phrase list does not know is put to the judge. Said yes
    to, it closes after her reply rather than cutting it; said no to, or
    handled by the model, or followed by more words, it does not."""
    asked: list = []

    async def says_goodbye(said: str, before: str) -> bool:
        asked.append((said, before))
        return "vado" in said

    bye, bye_cancels, _ = await run_pipeline(
        still_open=True, texts=("Ok, io adesso me ne vado.",), judge=says_goodbye, reply_takes=0.3)
    context = asked[:1] == [("Ok, io adesso me ne vado.", "Ti è piaciuto il quiz?")]
    no, _, _ = await run_pipeline(still_open=True, texts=(IGNORED,), judge=says_goodbye)
    handled, _, _ = await run_pipeline(still_open=False, texts=("me ne vado",), judge=says_goodbye)

    carried_on, _, _ = await run_pipeline(
        still_open=True, texts=("me ne vado", "anzi no, metti un timer di dieci minuti"),
        gap=BACKSTOP_DELAY + 0.3, judge=says_goodbye, reply_takes=1.5, wait=1.5)
    asked.clear()
    long_one = "ok me ne vado ma prima dimmi che tempo fa domani a Torino e poi accendi la luce"
    await run_pipeline(still_open=True, texts=(long_one,), judge=says_goodbye)
    ok = (bye == ["told 'Ok, io adesso me ne vado.'"] and bye_cancels == 0 and context and no == []
          and handled == [] and carried_on == [] and asked == [])
    print(f"judge:     {'PASS' if ok else 'FAIL'} — goodbye {bye} (cut {bye_cancels}), context {context}, "
          f"request {no}, model handled {handled}, carried on {carried_on}, long one asked {asked}")
    return ok


async def check_closer() -> bool:
    """A close waits for her reply, and a reply ending on a question is
    listened to rather than shut on (kitchen conversation 79, 2026-10-31)."""
    import bot

    bot.QUESTION_WINDOW, bot.REPLY_START = 0.6, 0.3
    results = {}

    async def scenario(name, reply, answer_in_window=False, talk_during_reply=False, reply_comes=True,
                       still_talking=0.0, tool=0.0, no_goodbye=False):
        speaking = {"on": False}
        awake = {"on": True}
        talking = {"on": still_talking > 0}
        busy = {"on": False}
        closed: list = []

        async def sleep_now(why):
            awake["on"] = False
            closed.append(why)

        closer = bot.Closer(lambda: speaking["on"], lambda: awake["on"], sleep_now,
                            talking=lambda: talking["on"], busy=lambda: busy["on"])
        task = asyncio.create_task(closer.close("the model said so", listen=lambda: no_goodbye))
        await asyncio.sleep(0.05)
        pending_during = closer.pending
        if still_talking:
            await asyncio.sleep(still_talking)
            talking["on"] = False
            closer.heard()
        if tool:
            busy["on"] = True
            await asyncio.sleep(tool)
            busy["on"] = False
        early = list(closed)
        if reply_comes:
            speaking["on"] = True
            await asyncio.sleep(0.3)
            if talk_during_reply:
                closer.heard()
            speaking["on"] = False
            closer.said(reply)
        await asyncio.sleep(1.1 + 0.3)
        closed_after_reply = list(closed)
        if answer_in_window:
            closer.heard()
        await asyncio.sleep(0.8)
        await asyncio.wait_for(task, 2)
        results[name] = (pending_during, closed_after_reply, closed)
        if early:
            results[name] += ("closed before the reply",)

    await scenario("goodbye", "Buona serata, sir.")
    await scenario("question, no answer", "Vuole che parliamo di qualcos'altro? O forse preferisce la musica?")
    await scenario("question, answered", "Vuole un'altra battuta?", answer_in_window=True)
    await scenario("talked over", "Buona serata.", talk_during_reply=True)
    await scenario("false wake, silent", "", reply_comes=False)
    await scenario("closed mid-sentence", "Vedo Bruno al bancone.", still_talking=2.0)
    await scenario("a tool before the goodbye", "Buona serata.", tool=2.0)
    await scenario("dimmi tu", "O magari vuoi ascoltare un po' di musica? Dimmi tu!")
    await scenario("closed unbidden", "Un uomo entra in un bar. Faccio da solo!", no_goodbye=True)
    await scenario("closed unbidden, answered", "Un uomo entra in un bar. Faccio da solo!",
                   no_goodbye=True, answer_in_window=True)
    want = {
        "goodbye": (True, ["the model said so"], ["the model said so"]),
        "question, no answer": (True, [], ["the model said so; no answer to her question"]),
        "question, answered": (True, [], []),
        "talked over": (True, [], []),
        "false wake, silent": (True, ["the model said so"], ["the model said so"]),
        "closed mid-sentence": (True, [], []),
        "a tool before the goodbye": (True, ["the model said so"], ["the model said so"]),
        "dimmi tu": (True, [], ["the model said so; no answer to her question"]),
        "closed unbidden": (True, [], ["the model said so; nothing more said"]),
        "closed unbidden, answered": (True, [], []),
    }
    wrong = {k: v for k, v in results.items() if v != want[k]}
    checks = [
        bot.asked_question("Ti va?"), bot.asked_question("«Ti va?»"), not bot.asked_question("Buona serata!"),
        bot.asked_question("Posso leggerti qualcosa, o mettere musica. Dimmi tu!"),
        bot.asked_question("I can play some music or read the news. Let me know."),
        not bot.asked_question("Quando hai voglia di altre barzellette fammelo sapere! A dopo!"),
        not bot.asked_question("D'accordo, basta così per ora."),
        bot.asked_question("E l'uomo: \"No, grazie, faccio da solo!\". Ti è piaciuta? Se no, ce n'è un'altra!"),
        not bot.asked_question("E il barista: \"Macchiato?\". E l'uomo: \"No, faccio da solo!\". A dopo!"),
    ]
    ok = not wrong and all(checks)
    print(f"closer:    {'PASS' if ok else 'FAIL'} — " + (", ".join(results) if ok else f"wrong {wrong}, questions {checks}"))
    return ok


def check_phrases() -> bool:
    cases = [
        # Farewells, including the ones the device really produced.
        ("All right, that's it.", True),
        ("Bye", True),
        ("Ok that's it then", True),
        ("yeah that's it for now", True),
        ("Alright, we're done.", True),
        ("okay thanks", True),
        ("no thanks", True),
        ("basta", True),
        ("Grazie.", True),
        ("shut up", True),
        ("that's all then", True),
        ("go back to sleep", True),
        # Stacked farewells. People do this constantly and the first two
        # versions of the matcher caught none of them, because they asked
        # whether the utterance *equalled* a farewell rather than whether it
        # was made of them. The first is verbatim off the display.
        ("bye that's it bye", True),
        ("ok bye then that's it", True),
        ("that's it thanks bye", True),
        ("no thanks that's all", True),
        ("grazie ciao", True),
        # Alex's own, missed on 2026-10-25.
        ("All right, sign off.", True),
        ("You can go.", True),
        ("you can go ahead and set a timer", False),
        # Let pass on 2026-10-31, and its relatives.
        ("Sì, va bene, dai. Ok, a posto così.", True),
        ("ok ci vediamo", True),
        ("I'm done, thanks", True),
        ("ho finito, grazie", True),
        ("va bene, buona serata", True),
        ("sì", False),
        ("sì, dai, mettila", False),
        ("è tutto a posto con il forno?", False),
        # Requests that merely start like one.
        ("stop the timer", False),
        ("cancel the pasta timer", False),
        ("thanks for that, what about tomorrow", False),
        ("Alright, so can you tell me if the TV upstairs is on or off?", False),
        ("ok add milk to the shopping list", False),
        ("what's the temperature", False),
        # Consuming from the front must not swallow the request behind it.
        ("bye the way what time is it", False),
        ("that's enough salt right", False),
        ("are we done with the oven", False),
        # Filler on its own must never end a conversation mid-recipe.
        ("ok", False),
        ("yep", False),
        ("alright", False),
        ("well", False),
    ]
    wrong = [(t, want) for t, want in cases if is_sign_off(t) != want]
    for text, want in wrong:
        print(f"  MISMATCH {text!r}: wanted {want}, got {not want}")
    print(f"phrases:   {len(cases) - len(wrong)}/{len(cases)} correct")
    return not wrong


async def check_pipeline() -> bool:
    return (
        await check_placement()
        and await check_backstop_defers()
        and await check_noise_closes()
        and await check_fragments()
        and await check_judge()
        and await check_closer()
    )


if __name__ == "__main__":
    passed = check_phrases() and asyncio.run(check_pipeline())
    sys.exit(0 if passed else 1)
