"""Rule-based understanding of meeting requests.

Used when no LLM key is configured, and as the fallback if the LLM call fails.
Handles phrasing like "tomorrow at 3 PM", "next Monday at 10 AM for one hour",
"a 30-minute meeting with Dr. Meera Iyer", "for the robotics team at 11".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .models import Attendee, Meeting, extract_emails

NUM_WORDS = {
    "forty five": 45, "forty-five": 45, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
    "sixty": 60, "ninety": 90,
}
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
TZ_ALIASES = {
    "ist": "Asia/Kolkata", "india time": "Asia/Kolkata",
    "pst": "America/Los_Angeles", "pdt": "America/Los_Angeles", "pacific time": "America/Los_Angeles",
    "est": "America/New_York", "edt": "America/New_York", "eastern time": "America/New_York",
    "cst": "America/Chicago", "central time": "America/Chicago",
    "gmt": "UTC", "utc": "UTC", "bst": "Europe/London", "uk time": "Europe/London",
    "london time": "Europe/London", "cet": "Europe/Paris", "cest": "Europe/Paris",
    "gst": "Asia/Dubai", "dubai time": "Asia/Dubai", "sgt": "Asia/Singapore",
    "jst": "Asia/Tokyo", "aest": "Australia/Sydney",
}
HINT_WORDS = ("morning", "afternoon", "evening", "tonight", "night", "lunch")
PM_HINTS = ("afternoon", "evening", "tonight", "night", "lunch")

_T = r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?"


@dataclass
class Ctx:
    """What the dialogue knows when it hands a message to the NLU."""
    now: datetime
    expecting: str | None = None          # field the assistant just asked about
    last_question: str | None = None
    allowed_emails: set[str] = field(default_factory=set)


# ---------------------------------------------------------------- preprocessing

def _prep(text: str) -> tuple[str, str]:
    """Returns (original-case text, normalised lower-case text)."""
    t = " " + text.strip() + " "
    t = re.sub(r"\b([ap])\.\s?m\.?", r"\1m", t, flags=re.I)
    t = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof)\.", r"\1", t)
    low = t.lower()
    low = re.sub(r"\b(?:an hour and a half|(?:one|1) and a half hours?|1\.5 hours?)\b", "90 minutes", low)
    low = re.sub(r"\b(?:half an hour|half[- ]hour)\b", "30 minutes", low)
    low = re.sub(r"\bquarter of an hour\b", "15 minutes", low)
    low = re.sub(r"\ban hour\b", "1 hour", low)
    for word, n in sorted(NUM_WORDS.items(), key=lambda kv: -len(kv[0])):
        low = re.sub(rf"\b{word}\b", str(n), low)
    return t, low


# ---------------------------------------------------------------- dates

def _month_day(day: int, month: int, year: int | None, today: date) -> date | None:
    try:
        d = date(year or today.year, month, day)
    except ValueError:
        return None
    if year is None and d < today:
        d = date(d.year + 1, month, day)
    return d


def parse_date(low: str, today: date) -> date | None:
    if re.search(r"\bday after tomorrow\b", low):
        return today + timedelta(days=2)
    if re.search(r"\b(?:tomorrow|tmrw|tmr|tomorow)\b", low):
        return today + timedelta(days=1)
    if re.search(r"\b(?:today|tonight|this (?:morning|afternoon|evening))\b", low):
        return today
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", low)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            pass
    mon = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{mon}(?:,?\s+(\d{{4}}))?", low)
    if m:
        return _month_day(int(m[1]), MONTHS[m[2]], int(m[3]) if m[3] else None, today)
    m = re.search(rf"\b{mon}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", low)
    if m:
        return _month_day(int(m[2]), MONTHS[m[1]], int(m[3]) if m[3] else None, today)
    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", low)   # DD/MM(/YYYY), Indian order
    if m:
        y = int(m[3]) if m[3] else None
        if y is not None and y < 100:
            y += 2000
        return _month_day(int(m[1]), int(m[2]), y, today)
    m = re.search(r"\b(?:next|this|coming)?\s*(mon|tue|wed|thu|fri|sat|sun)"
                  r"(?:day|sday|nesday|rsday|urday|s|r|rs)?\b", low)
    if m:
        target = WEEKDAYS[m[1]]
        ahead = (target - today.weekday()) % 7 or 7     # the next such day after today
        return today + timedelta(days=ahead)
    return None


# ---------------------------------------------------------------- times

def _to24(h: int, ampm: str | None, hint: str | None) -> int:
    if ampm == "pm":
        return h if h == 12 else h + 12
    if ampm == "am":
        return 0 if h == 12 else h
    if h == 0 or h > 12:
        return h                                  # already 24-hour
    if hint in PM_HINTS:
        return h if h == 12 else h + 12
    if hint == "morning":
        return h
    return h + 12 if 1 <= h <= 7 else h          # 8-11 -> morning, 12-7 -> afternoon/evening


def _fmt(h: int, m: int) -> str | None:
    if 0 <= h <= 23 and 0 <= m <= 59:
        return f"{h:02d}:{m:02d}"
    return None


def parse_time(low: str, expecting_time: bool = False, prior_hint: str | None = None):
    """Returns (start 'HH:MM' | None, end 'HH:MM' | None, hint | None)."""
    hint = next((w for w in HINT_WORDS if re.search(rf"\b{w}\b", low)), None) or prior_hint
    # drop dates so "2026-12-05" or "5/12" aren't read as times
    scrub = re.sub(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", " ", low)

    if re.search(r"\b(?:noon|midday)\b", scrub) and not re.search(r"\bafternoon\b", scrub):
        return "12:00", None, None

    m = re.search(rf"\b(from|between)?\s*{_T}\s*(?:-|–|to|till|until|and)\s*{_T}\b", scrub)
    if m and (m[1] or m[4] or m[7] or m[3] or m[6]):
        h1, m1, a1, h2, m2, a2 = int(m[2]), int(m[3] or 0), m[4], int(m[5]), int(m[6] or 0), m[7]
        end_h = _to24(h2, a2, hint)
        if a1 is None and a2:
            start_h = _to24(h1, a2, hint)
            if start_h * 60 + m1 > end_h * 60 + m2:
                start_h = _to24(h1, "am" if a2 == "pm" else "pm", hint)
        else:
            start_h = _to24(h1, a1, hint)
        s, e = _fmt(start_h, m1), _fmt(end_h, m2)
        if s and e:
            return s, e, None

    patterns = [
        rf"\b(?:at|@|by|around|after)\s+{_T}\b(?!\s*(?:minutes?|mins?|hours?|hrs?|people|persons))",
        rf"\b(\d{{1,2}})(?:[:.](\d{{2}}))?\s*(am|pm)\b",
        r"\b([01]?\d|2[0-3]):([0-5]\d)\b()",
    ]
    if expecting_time:
        patterns.append(rf"^\s*{_T}\s*$")
    for pat in patterns:
        m = re.search(pat, scrub)
        if m:
            s = _fmt(_to24(int(m[1]), m[3] or None, hint), int(m[2] or 0))
            if s:
                return s, None, None
    return None, None, (hint if hint and hint != prior_hint else None)


def parse_duration(low: str, expecting: bool = False) -> int | None:
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*-?\s*(?:minutes?|mins?|min)\b", low)
    if m:
        return int(float(m[1]))
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*-?\s*(?:hours?|hrs?|hr|h)\b", low)
    if m:
        return int(float(m[1]) * 60)
    if expecting:
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*$", low)
        if m:
            n = float(m[1])
            return int(n * 60) if n <= 4 else int(n)
    return None


# ---------------------------------------------------------------- people, title, extras

_STOP = (r"(?:tomorrow|today|tonight|on|at|next|this|coming|for|from|about|regarding|to|in|by|"
         r"and send|and invite|starting|between|around|titled|called|via|over|using|"
         r"description|agenda|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d+)")
_NOT_NAMES = {"me", "myself", "us", "him", "her", "them", "someone", "it", "a meeting", "meeting"}


def _clean_name(raw: str) -> str | None:
    n = raw.strip(" .,'\"")
    n = re.sub(r"^(?:my|our|the|a|an)\s+", "", n, flags=re.I).strip()
    if not n or n.lower() in _NOT_NAMES or len(n.split()) > 5:
        return None
    n = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof)\b(?!\.)", r"\1.", n)
    return n


def _split_people(segment: str) -> list[Attendee]:
    people: list[Attendee] = []
    for part in re.split(r"\s*(?:,|&|\band\b)\s*", segment):
        part = part.strip()
        if not part:
            continue
        emails = extract_emails(part)
        if emails:
            name = _clean_name(re.sub(r"[<(\[]?\S+@\S+[>)\]]?", "", part))
            people.append(Attendee(name=name, emails=emails))
        else:
            name = _clean_name(part)
            if name:
                people.append(Attendee(name=name))
    return people


def parse_attendees(text: str, expecting: bool = False) -> list[Attendee]:
    people: list[Attendee] = []
    for m in re.finditer(rf"\b(?:with|invite|inviting)\s+(.+?)(?=\s+{_STOP}\b|[;!?]|\.(?:\s|$)|$)",
                         text, re.I):
        people += _split_people(m[1])
    m = re.search(r"\bfor\s+(?:the\s+|my\s+|our\s+)?((?:[A-Za-z]+\s+){0,3}(?:team|group|class|club|"
                  r"committee|batch|department|squad))\b", text, re.I)
    if m:
        people.append(Attendee(name=m[1].strip()))
    if expecting and not people:
        seg = re.sub(r"^\s*(?:please\s+)?(?:invite|add|just|only)\s+", "", text, flags=re.I)
        people = _split_people(seg)
    # any other email in the message becomes an attendee too
    known = {e for p in people for e in p.emails}
    for e in extract_emails(text):
        if e not in known:
            people.append(Attendee(emails=[e]))
    return people


def parse_title(text: str) -> str | None:
    m = re.search(r"[\"“]([^\"”]{2,80})[\"”]", text)
    if m:
        return m[1].strip()
    end = r"(?=\s+(?:with|on|at|tomorrow|today|next|for|from|this)\b|[,;!?]|\.(?:\s|$)|$)"
    m = re.search(rf"\b(?:titled|called|named)\s+(.+?){end}", text, re.I)
    if m:
        t = m[1].strip(" .")
        return t[:1].upper() + t[1:] if t else None
    m = re.search(rf"\b(?:about|regarding|re:|to discuss|on the topic of)\s+(?:the\s+|our\s+|my\s+)?(.+?){end}",
                  text, re.I)
    if m:
        t = m[1].strip(" .")
        if not t:
            return None
        t = t[:1].upper() + t[1:]
        return f"{t} discussion" if len(t.split()) == 1 else t
    return None


def parse_timezone(text: str, low: str) -> str | None:
    m = re.search(r"\b([A-Z][a-z]+/[A-Z][A-Za-z_]+)\b", text)
    if m:
        try:
            ZoneInfo(m[1])
            return m[1]
        except Exception:
            pass
    for alias, tz in TZ_ALIASES.items():
        if re.search(rf"\b{alias}\b", low):
            return tz
    return None


# ---------------------------------------------------------------- the NLU

def merge_attendees(current: list[Attendee], new: list[Attendee]) -> list[Attendee]:
    out = list(current)
    for a in new:
        match = None
        for b in out:
            if (a.name and b.name and a.name.lower() == b.name.lower()) or (set(a.emails) & set(b.emails)):
                match = b
                break
        if match:
            for e in a.emails:
                if e not in match.emails:
                    match.emails.append(e)
            match.name = match.name or a.name
        else:
            out.append(a)
    return out


class RuleNLU:
    name = "rules"

    def update(self, meeting: Meeting, text: str, ctx: Ctx) -> Meeting:
        m = meeting.copy()
        orig, low = _prep(text)
        expecting = ctx.expecting

        d = parse_date(low, ctx.now.date())
        if d:
            m.date = d.isoformat()

        start, end, hint = parse_time(low, expecting in ("time", "datetime"), m.time_hint)
        if start:
            m.start_time, m.time_hint = start, None
        if end:
            m.end_time, m.duration_minutes = end, None
        if hint and not start:
            m.time_hint = hint

        dur = parse_duration(low, expecting == "duration")
        if dur and not end:
            m.duration_minutes, m.end_time = dur, None

        people = parse_attendees(orig, expecting == "attendees")
        if people:
            m.attendees = merge_attendees(m.attendees, people)
            m.no_attendees = False

        title = parse_title(orig)
        if title:
            m.title = title
        dm = re.search(r"\b(?:description|agenda|notes?)\s*(?:is|:|-)\s*(.+)$", orig, re.I)
        if dm:
            m.description = dm[1].strip()
        tz = parse_timezone(orig, low)
        if tz:
            m.timezone = tz
        if re.search(r"\b(?:no|without)\s+(?:google\s+)?(?:meet|video|link)\b|\bin[- ]person\b", low):
            m.add_meet = False
        if re.search(r"\b(?:don'?t|do not|without)\s+(?:send|sending)\b|\bno invit", low):
            m.send_invites = False
        return m
