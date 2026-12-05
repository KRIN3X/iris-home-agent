#!/usr/bin/env python3
"""Alex's Google Calendar, through Home Assistant's calendar entities.

Home Assistant's Google Calendar integration makes one `calendar.*` entity per
calendar on the account (the main one, plus holidays and birthdays if they are
subscribed). Reading looks at all of them; adding goes to one:
`KITCHEN_CALENDAR`, or the only calendar that is not a holiday or birthday
list. Hermes has no calendar, so this is the only way there is.

Days and times are read here rather than by the model. The voice model does
not reliably know today's date, and "Friday" worked out by it is a guess;
worked out here it is the calendar's Friday, and is said back as a date so a
wrong one is heard before it matters.
"""
from __future__ import annotations

import os
import re
from datetime import date, datetime, time, timedelta

from house import ha_call, ha_states

# Read-only calendars that come with a Google account; never the one to add to.
_SUBSCRIBED = re.compile(r"holiday|festiv|birthday|compleann|contacts|week_numbers", re.I)

_RELATIVE = {
    "today": 0, "oggi": 0, "tonight": 0, "stasera": 0, "this evening": 0,
    "tomorrow": 1, "domani": 1, "tomorrow night": 1, "domani sera": 1,
    "day after tomorrow": 2, "the day after tomorrow": 2, "dopodomani": 2,
}
_WEEKDAYS = {
    name: i
    for i, names in enumerate((
        ("monday", "lunedi", "lunedì"),
        ("tuesday", "martedi", "martedì"),
        ("wednesday", "mercoledi", "mercoledì"),
        ("thursday", "giovedi", "giovedì"),
        ("friday", "venerdi", "venerdì"),
        ("saturday", "sabato"),
        ("sunday", "domenica"),
    ))
    for name in names
}
_MONTHS = {
    name: i
    for i, names in enumerate((
        ("january", "jan", "gennaio"), ("february", "feb", "febbraio"),
        ("march", "mar", "marzo"), ("april", "apr", "aprile"), ("may", "maggio"),
        ("june", "jun", "giugno"), ("july", "jul", "luglio"),
        ("august", "aug", "agosto"), ("september", "sep", "sept", "settembre"),
        ("october", "oct", "ottobre"), ("november", "nov", "novembre"),
        ("december", "dec", "dicembre"),
    ), start=1)
    for name in names
}


def day_from(text: str, today: date | None = None) -> date:
    """'today', 'domani', 'Friday', 'next friday', '23 October', '2026-10-23'.

    A weekday is the next one to come, never today: "on Friday" said on a
    Friday means next week. Raises ValueError for anything else.
    """
    today = today or date.today()
    words = " ".join((text or "today").lower().replace(",", " ").split())
    words = re.sub(r"^(on|il|la|per|for)\s+", "", words)
    if words in _RELATIVE:
        return today + timedelta(days=_RELATIVE[words])
    if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", words):
        return date(int(m[1]), int(m[2]), int(m[3]))
    bare = re.sub(r"^(next|this|coming|prossimo|prossima|questo|questa)\s+|\s+(prossimo|prossima)$", "", words)
    if bare in _WEEKDAYS:
        ahead = (_WEEKDAYS[bare] - today.weekday()) % 7 or 7
        return today + timedelta(days=ahead)
    if m := re.fullmatch(r"(?:\w+\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-zà-ù]+)(?:\s+(\d{4}))?", words) or re.fullmatch(
        r"(?:\w+\s+)?([a-zà-ù]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s+(\d{4}))?", words
    ):
        first, second, year = m[1], m[2], m[3]
        day, month = (first, second) if first.isdigit() else (second, first)
        if month in _MONTHS:
            found = date(int(year) if year else today.year, _MONTHS[month], int(day))
            if not year and found < today:
                found = found.replace(year=today.year + 1)
            return found
    raise ValueError(text)


def time_from(text: str) -> time | None:
    """'20:00', '20.30', '8pm', '8:30 pm', 'alle 9', 'noon'. Blank is all day."""
    words = " ".join((text or "").lower().split())
    words = re.sub(r"^(at|alle|all'|ore|le)\s*", "", words)
    if not words or words in ("all day", "tutto il giorno"):
        return None
    if words in ("noon", "midday", "mezzogiorno"):
        return time(12, 0)
    m = re.fullmatch(r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", words)
    if not m:
        raise ValueError(text)
    hour, minute = int(m[1]), int(m[2] or 0)
    if m[3] and m[3].startswith("p") and hour < 12:
        hour += 12
    if m[3] and m[3].startswith("a") and hour == 12:
        hour = 0
    return time(hour, minute)


def spoken(day: date, at: time | None = None) -> str:
    """'Friday 23 October at 20:00', for reading back."""
    text = f"{day:%A} {day.day} {day:%B}"
    return f"{text} at {at:%H:%M}" if at else f"{text}, all day"


async def calendars() -> dict[str, str]:
    """Every calendar entity, id → name."""
    return {
        s["entity_id"]: s.get("attributes", {}).get("friendly_name", s["entity_id"])
        for s in await ha_states()
        if s["entity_id"].startswith("calendar.")
    }


def writable(found: dict[str, str]) -> str | None:
    if chosen := os.environ.get("KITCHEN_CALENDAR", "").strip():
        return chosen if chosen in found else None
    own = [e for e in found if not _SUBSCRIBED.search(e + " " + found[e])]
    return own[0] if len(own) == 1 else None


def _when(event: dict) -> tuple[str, str]:
    """(sort key, 'Fri 23 Oct 20:00–21:00' or 'Fri 23 Oct, all day')."""
    start, end = event["start"], event.get("end", "")
    if "T" not in start:
        day = date.fromisoformat(start)
        return start, f"{day:%a} {day.day} {day:%b}, all day"
    s, e = datetime.fromisoformat(start), datetime.fromisoformat(end) if end else None
    span = f"{s:%H:%M}" + (f"–{e:%H:%M}" if e and e.date() == s.date() else "")
    return s.strftime("%Y-%m-%dT%H:%M"), f"{s:%a} {s.day} {s:%b} {span}"


async def events(first: date, days: int = 1) -> dict:
    found = await calendars()
    if not found:
        return {"error": NOT_CONNECTED}
    days = max(1, min(int(days or 1), 31))
    start = datetime.combine(first, time())
    result = await ha_call(
        "calendar",
        "get_events",
        {
            "entity_id": list(found),
            "start_date_time": start.isoformat(sep=" "),
            "end_date_time": (start + timedelta(days=days)).isoformat(sep=" "),
        },
        response=True,
    )
    listed = []
    for entity, body in (result.get("service_response") or {}).items():
        for event in body.get("events", []):
            key, when = _when(event)
            item = {"when": when, "what": event.get("summary", "(no title)")}
            if event.get("location"):
                item["where"] = event["location"]
            if len(found) > 1:
                item["calendar"] = found.get(entity, entity)
            listed.append((key, item))
    period = spoken(first).removesuffix(", all day")
    if days > 1:
        period += f" to {spoken(first + timedelta(days=days - 1)).removesuffix(', all day')}"
    return {"period": period, "events": [item for _, item in sorted(listed, key=lambda p: p[0])] or "nothing"}


async def add(title: str, day: date, at: time | None, minutes: int = 60, where: str = "", note: str = "") -> dict:
    found = await calendars()
    if not found:
        return {"error": NOT_CONNECTED}
    target = writable(found)
    if not target:
        return {"error": "There is more than one calendar and none is set to add to; KITCHEN_CALENDAR must name one."}
    data = {"entity_id": target, "summary": title.strip()}
    if at:
        start = datetime.combine(day, at)
        end = start + timedelta(minutes=max(5, int(minutes or 60)))
        data |= {"start_date_time": start.isoformat(sep=" "), "end_date_time": end.isoformat(sep=" ")}
    else:
        data |= {"start_date": day.isoformat(), "end_date": (day + timedelta(days=1)).isoformat()}
    if where.strip():
        data["location"] = where.strip()
    if note.strip():
        data["description"] = note.strip()
    await ha_call("calendar", "create_event", data)
    return {"ok": True, "added": title.strip(), "on": spoken(day, at), "calendar": found[target]}


NOT_CONNECTED = (
    "No calendar is connected yet. Say so plainly, and offer to remind them "
    "at the time instead; if they want that, it is leave_errand with person 'me', "
    "when the day and time, and at this device."
)
