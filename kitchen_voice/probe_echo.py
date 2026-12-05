#!/usr/bin/env python3
"""Is the assistant triggering herself on the tail of her own voice?

Reported 2026-10-08: she answered a question nobody asked, into a quiet room.

The thing to measure is the gap between the assistant finishing a reply and
the next "user started speaking". A person answers after a pause that varies
with what was said and whether they were ready. An echo tail re-triggering the
detector cannot vary like that: it is governed by the hangover plus however
long the speaker takes to drain, so it lands at nearly the same delay every
time. A tight cluster just above HANGOVER is the signature.

The second number is turn length. A sub-second "utterance" that still produces
a full reply means the model was handed almost nothing and invented the rest.

Reads only the journal, changes nothing.

    python3 probe_echo.py [days]
"""

import re
import subprocess
import sys
from collections import Counter
from datetime import datetime

DAYS = sys.argv[1] if len(sys.argv) > 1 else "7"
STAMP = re.compile(r"^(\S+)")


def when(line: str) -> float:
    return datetime.fromisoformat(STAMP.match(line).group(1)).timestamp()


def main() -> None:
    log = subprocess.run(
        ["journalctl", "--user", "-u", "kitchen-voice.service",
         "--since", f"{DAYS} days ago", "--no-pager", "-o", "short-iso"],
        capture_output=True, text=True, check=True).stdout

    gaps: list[float] = []
    turns: list[float] = []
    # (gap, turn length) for turns that followed a reply, so the two can be
    # cross-referenced. An echo tail is short *and* prompt; a person is not
    # reliably either.
    paired: list[tuple[float, float]] = []
    stopped: float | None = None
    started: float | None = None
    pending: float | None = None
    wakes = 0

    for line in log.splitlines():
        if "wake word heard" in line:
            wakes += 1
            # A fresh wake is not a reply to anything, so it must not count.
            stopped = None
        elif "Bot stopped speaking" in line and "_bot_stopped_speaking" in line:
            stopped = when(line)
        elif "_on_user_turn_started" in line:
            started = when(line)
            pending = None
            if stopped is not None:
                pending = started - stopped
                gaps.append(pending)
                stopped = None
        elif "_on_user_turn_stopped" in line and started is not None:
            length = when(line) - started
            turns.append(length)
            if pending is not None:
                paired.append((pending, length))
            started = pending = None

    if not gaps:
        print("nothing to measure in that window")
        return

    print(f"{wakes} wakes, {len(gaps)} turns that followed a reply\n")
    print("gap between her finishing and the next 'user' turn starting:")
    edges = [(0.5, "under 0.5s"), (1.0, "0.5 - 1.0s"), (1.5, "1.0 - 1.5s"),
             (2.5, "1.5 - 2.5s"), (5.0, "2.5 - 5s"), (1e9, "over 5s")]
    buckets: Counter[str] = Counter()
    for gap in gaps:
        buckets[next(name for edge, name in edges if gap < edge)] += 1
    for _, name in edges:
        count = buckets[name]
        print(f"  {name:12} {count:4}  {'#' * round(count / len(gaps) * 50)}")

    quick = sum(1 for gap in gaps if gap < 2.5)
    print(f"\n  {quick}/{len(gaps)} ({quick / len(gaps):.0%}) within 2.5s of her "
          "finishing")

    if turns:
        ordered = sorted(turns)
        brief = sum(1 for t in turns if t < 1.5)
        print(f"\nlength of each 'user' turn ({len(turns)} measured):")
        print(f"  under 1.5s: {brief} ({brief / len(turns):.0%})")
        print(f"  shortest {ordered[0]:.2f}s   median "
              f"{ordered[len(ordered) // 2]:.2f}s   longest {ordered[-1]:.2f}s")

    if paired:
        print("\nhow long the turn was, grouped by how soon it arrived:")
        print(f"  {'arrived':14} {'n':>4} {'median turn':>12} {'under 1.5s':>11}")
        for low, high, label in [(0, 1.5, "within 1.5s"), (1.5, 2.5, "1.5 - 2.5s"),
                                 (2.5, 5.0, "2.5 - 5s"), (5.0, 1e9, "after 5s")]:
            group = [t for g, t in paired if low <= g < high]
            if not group:
                continue
            order = sorted(group)
            brief = sum(1 for t in group if t < 1.5)
            print(f"  {label:14} {len(group):4} {order[len(order) // 2]:11.2f}s"
                  f" {brief / len(group):10.0%}")
        print("\n  If the prompt ones are also the short ones, that is her own"
              "\n  tail being heard rather than anybody speaking.")


if __name__ == "__main__":
    main()
