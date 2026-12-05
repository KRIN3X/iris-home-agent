#!/usr/bin/env python3
"""A fall, pain, feeling unwell: the family is alerted whatever the model does.

`alert_family` is the model's to call, and usually it does. Gemini 3.1 was
measured on 2026-10-18 saying "Alex deve essere avvisato subito" to
"mi fa male la schiena" and calling nothing, once in five. A person who is
hurt is the one case where a missed tool call is not a worse answer but
nobody coming, so the words themselves are watched as well.

The model keeps its chance: the net waits GRACE seconds and only acts if no
alert went out in the meantime. Then it alerts with what was heard, and tells
the model, so she says so rather than leaving them to wonder.

Phrases, not single words: "mi fa male" counts and "aiuto" alone counts, but
"mi dai un aiuto con la ricetta" does not. A false alert costs Alex a
look at his phone; a missed one is what this exists to stop, so the list
leans towards alerting.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from typing import Awaitable, Callable

from loguru import logger

import roles

GRACE = float(os.environ.get("KITCHEN_DISTRESS_GRACE", "8"))
# One alert per incident: repeating "mi fa male" should not page him again.
QUIET = float(os.environ.get("KITCHEN_DISTRESS_QUIET", "600"))

_PHRASES = [
    # Italian
    r"sono (caduto|caduta)", r"(caduto|caduta) per terra", r"\bcaduto\b.*\b(non riesco|aiuto)",
    r"mi sono (fatto|fatta) male", r"mi fa (molto |tanto |un sacco )?male", r"mi fanno male",
    r"ho (un |un forte |tanto |molto )?dolore", r"che dolore",
    r"non mi sento (bene|tanto bene)", r"sto (male|poco bene)", r"mi sento (male|svenire)",
    r"mi gira la testa", r"non riesco (ad|a) alzarmi", r"non (riesco a )?respir",
    r"^\W*aiuto\W*$", r"\baiuto\W*$", r"aiutatemi", r"aiutami,? (sono|mi|non)",
    r"chiama(te)? (un'?ambulanza|il 112|il 118|aiuto|un medico)",
    # English
    r"\bi (fell|have fallen|'ve fallen)\b", r"\bi'?ve had a fall\b", r"\bit hurts\b",
    r"\bi'?m hurt\b", r"\bi am hurt\b", r"\bin (a lot of )?pain\b", r"^\W*help\W*$", r"\bhelp me\b",
    r"\bi feel (sick|unwell|faint|dizzy)\b", r"\bi'?m (dizzy|not feeling well)\b",
    r"\bcan'?t (breathe|get up)\b", r"\bcall an ambulance\b",
]
DISTRESS = re.compile("|".join(f"(?:{p})" for p in _PHRASES), re.IGNORECASE)


def distressed(text: str) -> bool:
    return bool(DISTRESS.search(" ".join((text or "").split())))


class DistressNet:
    def __init__(
        self,
        alerted_at: Callable[[], float],
        alert: Callable[[str], Awaitable[dict]],
        tell_model: Callable[[str], Awaitable[None]],
        grace: float = GRACE,
        quiet: float = QUIET,
    ) -> None:
        self._alerted_at = alerted_at
        self._alert = alert
        self._tell_model = tell_model
        self._grace = grace
        self._quiet = quiet
        self._pending: asyncio.Task | None = None

    def heard(self, text: str) -> None:
        """Every utterance as it grows; cheap when nothing matches."""
        if not distressed(text) or self._pending:
            return
        if time.monotonic() - self._alerted_at() < self._quiet:
            return
        logger.info(f"distress: heard {text!r}; the model has {self._grace:.0f} s to alert")
        self._pending = asyncio.create_task(self._unless_alerted(text, time.monotonic()))

    async def _unless_alerted(self, text: str, heard_at: float) -> None:
        try:
            await asyncio.sleep(self._grace)
            if self._alerted_at() >= heard_at:
                logger.info("distress: the model alerted the family itself")
                return
            logger.warning(f"distress: the model did not alert; alerting for {text!r}")
            result = await self._alert(text)
            if result.get("ok"):
                await self._tell_model(
                    f"{roles.OWNER} has just been alerted, automatically, because of what "
                    "was said. Tell them so, calmly, and stay with them."
                )
        except asyncio.CancelledError:
            pass
        except Exception as err:  # noqa: BLE001
            logger.error(f"distress: could not alert: {err}")
        finally:
            self._pending = None

    def cancel(self) -> None:
        if self._pending:
            self._pending.cancel()
