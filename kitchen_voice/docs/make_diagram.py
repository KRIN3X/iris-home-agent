#!/usr/bin/env python3
"""Draw the kitchen assistant's pipeline as an SVG.

Written rather than drawn by hand so the diagram can be corrected when the
system is: every box below names something real in the code, and a box that
stops being true is a line to edit here rather than an image to redraw.

    python3 docs/make_diagram.py
"""

from __future__ import annotations

from pathlib import Path

W, H = 1800, 1500

FONT = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace"

# fill, border, title colour
STYLES = {
    "device": ("#e6eefc", "#5b8def", "#1e3a8a"),
    "pipe": ("#eceefe", "#6366f1", "#312e81"),
    "model": ("#f5e9fd", "#9333ea", "#581c87"),
    "who": ("#fff6e5", "#f59e0b", "#7c4a03"),
    "tool": ("#e6f7ef", "#10b981", "#065f46"),
    "store": ("#f0eee9", "#9a8c73", "#4a3f2b"),
    "chat": ("#e4f5ec", "#059669", "#064e3b"),
    "note": ("#f8f9fb", "#cbd2dc", "#475569"),
}

parts: list[str] = []


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def panel(x, y, w, h, number, title) -> None:
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" '
        f'fill="#f7f8fa" stroke="#d6dbe3" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{x + 24}" y="{y + 36}" font-family="{FONT}" font-size="19" '
        f'font-weight="700" fill="#0f172a">{esc(number)}</text>'
    )
    parts.append(
        f'<text x="{x + 24 + 26}" y="{y + 36}" font-family="{FONT}" font-size="19" '
        f'font-weight="600" fill="#334155">{esc(title)}</text>'
    )


def box(x, y, w, h, kind, title, lines=(), mono=False) -> None:
    fill, stroke, ink = STYLES[kind]
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.6"/>'
    )
    family = MONO if mono else FONT
    top = y + (26 if lines else h / 2 + 5)
    parts.append(
        f'<text x="{x + w / 2}" y="{top}" text-anchor="middle" font-family="{family}" '
        f'font-size="14.5" font-weight="650" fill="{ink}">{esc(title)}</text>'
    )
    for i, line in enumerate(lines):
        parts.append(
            f'<text x="{x + w / 2}" y="{top + 20 + i * 17}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="12.5" fill="#53606f">{esc(line)}</text>'
        )


def edge(points, label=None, dashed=False, colour="#7a8699", label_dy=-7) -> None:
    path = " ".join(("M" if i == 0 else "L") + f"{x},{y}" for i, (x, y) in enumerate(points))
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    parts.append(
        f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="1.9"{dash} '
        f'marker-end="url(#arrow)" stroke-linejoin="round"/>'
    )
    if label:
        # Midpoint of the longest straight run, so a label never lands on a corner.
        best, span = points[0], -1.0
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            if (length := abs(x2 - x1) + abs(y2 - y1)) > span:
                span, best = length, ((x1 + x2) / 2, (y1 + y2) / 2)
        parts.append(
            f'<text x="{best[0]}" y="{best[1] + label_dy}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="11.5" fill="#64748b">{esc(label)}</text>'
        )


def note(x, y, text, anchor="start", size=11.5) -> None:
    parts.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{FONT}" '
        f'font-size="{size}" font-style="italic" fill="#7c8798">{esc(text)}</text>'
    )


# ---------------------------------------------------------------- title ----

parts.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
parts.append(
    f'<text x="60" y="56" font-family="{FONT}" font-size="30" font-weight="700" '
    f'fill="#0f172a">Kitchen voice assistant — the whole pipeline</text>'
)
parts.append(
    f'<text x="60" y="86" font-family="{FONT}" font-size="15" fill="#64748b">'
    f'Echo Show 5 (LineageOS 18.1 / Android 11) · Pipecat 1.12 · OpenAI Realtime · '
    f'Frigate faces · Home Assistant · Hermes on WhatsApp</text>'
)

# ------------------------------------------------- 1 · the live path ----

panel(60, 110, 840, 900, "1", "The live path — a sentence, end to end")

SX, SW = 250, 460          # the pipeline spine
box(SX, 160, SW, 70, "device", "Echo Show 5 — kitchen display",
    ["microphone · speaker · 960×480 touch kiosk"])
box(SX, 252, SW, 62, "device", "Caddy (HTTPS, token-gated)  →  server.py :7860",
    ["SmallWebRTCTransport over the LAN"])

box(SX, 338, SW, 50, "pipe", "transport.input()")
box(SX, 400, SW, 56, "pipe", "EchoGate",
    ["its own voice cannot trip the wake word"])
box(SX, 468, SW, 62, "pipe", "WakeGate",
    ["holds every frame until the wake word"])
box(SX, 542, SW, 50, "pipe", "aggregators.user()")
box(SX, 604, SW, 62, "pipe", "SignOff",
    ["farewell backstop, 1.2 s behind the model"])
box(SX, 678, SW, 74, "model", "llm — OpenAI Realtime",
    ["gpt-realtime-2.1 · speech in, speech out", "one WebSocket session, renewed at 50 min"])
box(SX, 764, SW, 56, "pipe", "transport.output()",
    ["+ aggregators.assistant()"])

box(95, 468, 140, 62, "tool", "openWakeWord", ["Wyoming"])

for a, b in ((230, 252), (314, 338), (388, 400), (456, 468), (530, 542), (592, 604), (666, 678),
             (752, 764)):
    edge([(SX + SW / 2, a), (SX + SW / 2, b)])

edge([(SX, 492), (235, 492)], colour="#9aa4b2")
edge([(235, 512), (SX, 512)], colour="#9aa4b2")
note(165, 553, "PREROLL = 0", anchor="middle")
note(165, 568, "nothing from before", anchor="middle")
note(165, 583, "the wake word leaves", anchor="middle")
note(165, 598, "the house", anchor="middle")

# The reply, back to the speaker.
edge([(SX + SW, 792), (790, 792), (790, 195), (SX + SW, 195)], colour="#5b8def")
note(812, 470, "the reply,", anchor="middle")
note(812, 486, "spoken", anchor="middle")

note(80, 862, "On every wake the gate opens for 25 s and restarts that clock on each utterance,")
note(80, 882, "so a conversation continues naturally. end_conversation (or the SignOff backstop)")
note(80, 902, "closes it; closing also clears whatever the model half-heard.")
note(80, 940, "Session renewed at 50 min, hard limit 57: a dropped sentence beats a dead assistant.")
note(80, 975, "Continuous listening is processed in memory only — never written to disk.")

# ------------------------------------- 2 · what it knows and can do ----

panel(930, 110, 810, 900, "2", "What it knows, and what it can do")

box(960, 162, 750, 112, "tool", "Tools the model calls directly",
    ["set_timer · cancel_timer · check_timers · house_conditions · control_device",
     "add_to_shopping_list · read_shopping_list · look_at_kitchen",
     "record_habit · check_habit · ask_hermes      + end_conversation"])

box(960, 300, 178, 66, "tool", "Home Assistant", ["timers · sensors", "TV · shopping list"])
box(1150, 300, 178, 66, "tool", "Frigate", ["look_at_kitchen", "snapshot"])
box(1340, 300, 178, 66, "store", "habits.db", ["the daily diary", "chmod 0600"])
box(1530, 300, 180, 66, "chat", "Hermes gateway", ["ask_hermes —", "household memory"])

for cx in (1049, 1239, 1429, 1620):
    edge([(cx, 274), (cx, 300)])

parts.append('<line x1="960" y1="396" x2="1710" y2="396" stroke="#dde2e9" stroke-width="1.5"/>')

box(960, 424, 360, 62, "who", "Tapo camera → Frigate 0.18",
    ["face recognition, mounted high"])
box(960, 502, 360, 62, "who", "Home Assistant automation",
    ["input_text.kitchen_present_ids"])
box(960, 580, 360, 62, "who", "KitchenPresence",
    ["polls the set every 5 s"])
box(1350, 424, 360, 70, "who", "people.yaml",
    ["speaks[] · greet · also_called", "relation · born · routines"])
box(1350, 510, 360, 62, "who", "language_for()",
    ["the language the room shares"])

edge([(1140, 486), (1140, 502)])
edge([(1140, 564), (1140, 580)])
edge([(1530, 494), (1530, 510)])
edge([(1320, 611), (1340, 611), (1340, 560), (1350, 560)], colour="#c99a3d")

box(960, 664, 750, 76, "who", "Injected into the session at every wake",
    ["boundary() — the previous conversation is over, begin as if for the first time",
     "briefing() — who is probably here, what is known, which language to speak"])

edge([(1140, 642), (1140, 664)])
edge([(1530, 572), (1530, 650), (1340, 650), (1340, 664)], colour="#c99a3d")

box(960, 776, 750, 68, "store", "Written down, and nowhere else",
    ["habits.db · errands.db (0600) · errand-proof/ (0700, pruned after 7 days)",
     "transcripts are never logged by default"])

note(950, 886, "Nonno has only Italian, so Italian is the one language he and Alex share —")
note(950, 906, "a fact about two people, not a rule written for the pair.")
note(950, 944, "boundary() exists because an open session never clears its transcript: a stale")
note(950, 964, "farewell swallowed 4 errands in 6 before it was added, and reported success.")

# Inter-panel: tool calls out, context in.
edge([(SX + SW, 690), (908, 690), (908, 218), (960, 218)], label="tool calls", colour="#10b981")
edge([(960, 702), (922, 702), (922, 730), (SX + SW, 730)], colour="#f59e0b")

# ------------------------------------ 3 · speaking unasked: errands ----

panel(60, 1040, 1680, 420, "3", "Speaking unasked — the errand loop, and the habit nudge")

box(90, 1096, 330, 62, "chat", "WhatsApp — you", ['"tell dad to take his pill"'])
box(445, 1096, 310, 62, "chat", "Hermes bridge", ["Node, self-chat session"])
box(780, 1096, 370, 62, "chat", "Hermes gateway + skill",
    ["smart-home/kitchen-errand"])
box(1175, 1096, 245, 62, "tool", "errand.py send", ["--to --after --from"])
box(1445, 1096, 265, 62, "store", "errands.db", ["SQLite, chmod 0600"])

edge([(420, 1127), (445, 1127)])
edge([(755, 1127), (780, 1127)])
edge([(1150, 1127), (1175, 1127)])
edge([(1420, 1127), (1445, 1127)])

box(1175, 1200, 535, 68, "pipe", "Errands — a 6 s sweep",
    ["waits for the right face, and for a quiet moment"])
box(700, 1200, 440, 68, "model", "speak()",
    ["the gist as an instruction, never a script", "mic opens for 25 s so it can be answered"])
box(90, 1200, 575, 68, "who", "Reminders — routines from people.yaml",
    ["the same speak(), gated on presence and the hour"])

edge([(1577, 1158), (1577, 1200)])
edge([(1175, 1234), (1140, 1234)])
edge([(665, 1234), (700, 1234)])

box(700, 1316, 440, 62, "store", "Frigate cuts the clip",
    ["−3 s → +60 s · reaction.mp4, with sound"])
box(90, 1316, 575, 62, "chat", "Hermes cron, every 5 min",
    ["errand.py report → MEDIA: → back to WhatsApp"])
box(1175, 1316, 535, 62, "note", "The receipt waits for the clip",
    ["a delivered errand is held back until the video exists"])

edge([(920, 1268), (920, 1316)])
edge([(700, 1347), (665, 1347)])
edge([(1140, 1347), (1175, 1347)])
edge([(90, 1347), (75, 1347), (75, 1127), (90, 1127)], colour="#059669")

# speak() reaches the live session.
edge([(730, 1200), (730, 1025), (75, 1025), (75, 715), (SX, 715)],
     label="spoken through the open session", colour="#9333ea", label_dy=-10)

svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}">'
    '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
    'markerHeight="7" orient="auto-start-reverse">'
    '<path d="M0,1 L9,5 L0,9 z" fill="#7a8699"/></marker></defs>'
    + "".join(parts)
    + "</svg>"
)

out = Path(__file__).with_name("pipeline.svg")
out.write_text(svg)
print(f"{out}  ({len(svg) // 1024} KiB)")
