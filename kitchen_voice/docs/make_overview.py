#!/usr/bin/env python3
"""Draw the kitchen assistant at the level of stacks, not functions.

The companion to make_diagram.py. That one names every component; this one is
for explaining the system to somebody in a minute, so each box is a layer and
nothing smaller.

    python3 docs/make_overview.py
"""

from __future__ import annotations

from pathlib import Path

W, H = 1700, 1010
FONT = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# zone fill, zone border, box fill, box border, title ink
ZONES = {
    "kitchen": ("#f3f7ff", "#bcd0f7", "#e6eefc", "#5b8def", "#1e3a8a"),
    "home": ("#f6f8f7", "#c9d6cf", "#e6f7ef", "#10b981", "#065f46"),
    "listen": ("#f6f8f7", "#c9d6cf", "#eceefe", "#6366f1", "#312e81"),
    "cloud": ("#faf5ff", "#c9a7ef", "#f5e9fd", "#9333ea", "#581c87"),
    "phone": ("#f2fbf6", "#a7dcc0", "#e4f5ec", "#059669", "#064e3b"),
}

parts: list[str] = []


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def zone(x, y, w, h, kind, title, subtitle="", dashed=False) -> None:
    fill, border, *_ = ZONES[kind]
    dash = ' stroke-dasharray="9 6"' if dashed else ""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" '
                 f'fill="{fill}" stroke="{border}" stroke-width="2"{dash}/>')
    parts.append(f'<text x="{x + 24}" y="{y + 38}" font-family="{FONT}" font-size="20" '
                 f'font-weight="700" fill="#0f172a">{esc(title)}</text>')
    if subtitle:
        parts.append(f'<text x="{x + 24}" y="{y + 62}" font-family="{FONT}" '
                     f'font-size="13.5" fill="#64748b">{esc(subtitle)}</text>')


def box(x, y, w, h, kind, title, lines=()) -> None:
    *_, fill, border, ink = ZONES[kind]
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" '
                 f'fill="{fill}" stroke="{border}" stroke-width="2"/>')
    top = y + (34 if lines else h / 2 + 6)
    parts.append(f'<text x="{x + w / 2}" y="{top}" text-anchor="middle" '
                 f'font-family="{FONT}" font-size="17" font-weight="700" '
                 f'fill="{ink}">{esc(title)}</text>')
    for i, line in enumerate(lines):
        parts.append(f'<text x="{x + w / 2}" y="{top + 24 + i * 19}" text-anchor="middle" '
                     f'font-family="{FONT}" font-size="13.5" fill="#53606f">{esc(line)}</text>')


def arrow(points, label=None, dashed=False, dy=-8, colour="#7a8699") -> None:
    path = " ".join(("M" if i == 0 else "L") + f"{x},{y}" for i, (x, y) in enumerate(points))
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    parts.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2.2"{dash} '
                 f'marker-end="url(#head)" stroke-linejoin="round"/>')
    if label:
        best, span = points[0], -1.0
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            if (length := abs(x2 - x1) + abs(y2 - y1)) > span:
                span, best = length, ((x1 + x2) / 2, (y1 + y2) / 2)
        parts.append(f'<text x="{best[0]}" y="{best[1] + dy}" text-anchor="middle" '
                     f'font-family="{FONT}" font-size="13" fill="#475569">{esc(label)}</text>')


def heading(x, y, text) -> None:
    parts.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="12.5" '
                 f'font-weight="700" letter-spacing="1.5" fill="#94a3b8">{esc(text.upper())}</text>')


# ------------------------------------------------------------------ title --

parts.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
parts.append(f'<text x="40" y="62" font-family="{FONT}" font-size="32" font-weight="700" '
             f'fill="#0f172a">Kitchen AI — the big picture</text>')
parts.append(f'<text x="40" y="94" font-family="{FONT}" font-size="15.5" fill="#64748b">'
             f'How the pieces fit together. For every component, see pipeline.png.</text>')

# ------------------------------------------------------------------ zones --

zone(40, 130, 290, 770, "kitchen", "In the kitchen")
zone(360, 130, 890, 770, "home", "Home server", "everything here stays in the house")
zone(1280, 130, 380, 360, "cloud", "Cloud", "leaves the house", dashed=True)
zone(1280, 530, 380, 370, "phone", "Your phone")

# ---------------------------------------------------------------- devices --

box(70, 230, 230, 130, "kitchen", "Kitchen display", ["Echo Show 5", "mic · speaker · touch"])
box(70, 600, 230, 110, "kitchen", "Kitchen camera", ["sees who is there"])

# -------------------------------------------------------------- listening --

heading(400, 215, "Listening")
box(400, 230, 230, 110, "listen", "Wake word", ["always on, all local", "hears only her name"])
box(680, 230, 520, 110, "listen", "Voice pipeline",
    ["lets sound out only once she is woken", "mutes while she talks · ignores silence"])

# ------------------------------------------------------- knowing & doing --

# Above the tool bus rather than between it and the boxes, where the first
# drop arrow would run straight through it.
heading(400, 545, "Knowing & doing")
LOWER = [
    (400, "Who's here", ["face recognition", "picks the language"]),
    (610, "House control", ["Home Assistant", "TV · timers · sensors"]),
    (820, "Memory", ["habits & errands", "local database"]),
    (1030, "Household agent", ["Hermes", "the long memory"]),
]
for x, title, lines in LOWER:
    box(x, 600, 190, 110, "home", title, lines)

# ------------------------------------------------------ cloud and phone --

box(1310, 230, 320, 130, "cloud", "Realtime voice model",
    ["OpenAI", "hears · thinks · speaks"])
box(1310, 600, 320, 110, "phone", "WhatsApp", ["send her errands", "get video receipts back"])

# ----------------------------------------------------------------- arrows --

arrow([(300, 285), (398, 285)], "sound")
arrow([(630, 285), (678, 285)])
arrow([(1200, 268), (1308, 268)], "your voice")
arrow([(1310, 322), (1202, 322)], "her reply", dy=20)
arrow([(760, 340), (760, 410), (185, 410), (185, 362)], "her reply, to the speaker")
arrow([(300, 655), (398, 655)], "faces")

# The tool bus: the voice model reaches everything below through the pipeline.
parts.append('<path d="M940,340 L940,560" fill="none" stroke="#7a8699" stroke-width="2.2"/>')
parts.append('<path d="M495,560 L1125,560" fill="none" stroke="#7a8699" stroke-width="2.2"/>')
for x, *_ in LOWER:
    arrow([(x + 95, 560), (x + 95, 598)])
parts.append(f'<text x="952" y="470" font-family="{FONT}" font-size="13" '
             f'fill="#475569">context &amp; tools</text>')
parts.append(f'<text x="952" y="488" font-family="{FONT}" font-size="13" '
             f'fill="#475569">she can reach for</text>')

arrow([(1308, 640), (1222, 640)], "errands in", dy=-10)
arrow([(1222, 680), (1308, 680)], "receipts out", dy=22)
arrow([(1125, 710), (1125, 765), (915, 765), (915, 712)], "queues an errand", dashed=True, dy=20)

parts.append(f'<text x="400" y="840" font-family="{FONT}" font-size="14" font-style="italic" '
             f'fill="#64748b">Errands and reminders can make her speak first — '
             f'when the camera sees the right person walk in.</text>')

# ------------------------------------------------------------ privacy band --

parts.append('<rect x="40" y="930" width="1620" height="56" rx="12" fill="#f8fafc" '
             'stroke="#e2e8f0" stroke-width="1.5"/>')
parts.append(f'<text x="64" y="964" font-family="{FONT}" font-size="14.5" fill="#334155">'
             f'<tspan font-weight="700">Stays home:</tspan> wake word, faces, house control, '
             f'habits, errands.     '
             f'<tspan font-weight="700">Leaves the house:</tspan> sound after the wake word '
             f'(to OpenAI), messages and clips (WhatsApp).</text>')

defs = ('<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
        'markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        'fill="#7a8699"/></marker></defs>')

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
       f'viewBox="0 0 {W} {H}">{defs}{"".join(parts)}</svg>')
out = Path(__file__).with_name("overview.svg")
out.write_text(svg)
print(out)
