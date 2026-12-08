"""Meeting data model and small shared helpers."""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

DEFAULT_TZ = "Asia/Kolkata"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

GROUP_WORDS = ("team", "group", "class", "committee", "members", "everyone",
               "squad", "batch", "department", "club", "crew", "panel", "staff")


def normalize_spoken_email(text: str) -> str:
    """'john dot smith at gmail dot com' -> 'john.smith@gmail.com' (speech-to-text output)."""
    t = re.sub(r"\s*\b(?:at the rate(?: of)?|at)\b\s*", "@", text, flags=re.I)
    t = re.sub(r"\s*\bdot\b\s*", ".", t, flags=re.I)
    t = re.sub(r"\s*\bunderscore\b\s*", "_", t, flags=re.I)
    t = re.sub(r"\s*\b(?:hyphen|dash)\b\s*", "-", t, flags=re.I)
    return t


def extract_emails(text: str, spoken: bool = False) -> list[str]:
    """Emails written in the text. With spoken=True, also understands 'x at y dot com'."""
    found = EMAIL_RE.findall(text)
    if not found and (spoken or re.search(r"\bdot\b", text, re.I)):
        found = EMAIL_RE.findall(normalize_spoken_email(text))
    out: list[str] = []
    for e in found:
        e = e.strip(".").lower()
        if e not in out:
            out.append(e)
    return out


def emails_user_said(texts: list[str]) -> set[str]:
    """Every address that appears (typed or spelled out) in the user's messages."""
    allowed: set[str] = set()
    for t in texts:
        allowed.update(e.strip(".").lower() for e in EMAIL_RE.findall(t))
        allowed.update(e.strip(".").lower() for e in EMAIL_RE.findall(normalize_spoken_email(t)))
    return allowed


@dataclass
class Attendee:
    name: str | None = None
    emails: list[str] = field(default_factory=list)
    skipped: bool = False          # user chose not to invite (no email available)
    from_contacts: bool = False    # email came from contacts.json

    @property
    def is_group(self) -> bool:
        return bool(self.name) and any(re.search(rf"\b{w}\b", self.name.lower()) for w in GROUP_WORDS)

    @property
    def is_role(self) -> bool:
        """'professor', 'project team' (lower-case descriptions) vs proper names like 'John'."""
        return bool(self.name) and self.name[:1].islower()

    def pretty_name(self) -> str | None:
        if not self.name:
            return None
        return self.name[:1].upper() + self.name[1:] if self.is_role else self.name

    def display(self) -> str:
        name = self.pretty_name()
        if name and self.emails:
            return f"{name} <{', '.join(self.emails)}>"
        if self.emails:
            return ", ".join(self.emails)
        if self.skipped:
            return f"{name} (no email, not invited)"
        return name or "?"


@dataclass
class Meeting:
    title: str | None = None
    date: str | None = None             # YYYY-MM-DD
    start_time: str | None = None       # HH:MM, 24-hour, in `timezone`
    end_time: str | None = None         # HH:MM
    duration_minutes: int | None = None
    time_hint: str | None = None        # "evening" etc. when no exact time was given
    attendees: list[Attendee] = field(default_factory=list)
    no_attendees: bool = False          # user said there is nobody else to invite
    description: str | None = None
    timezone: str = DEFAULT_TZ
    add_meet: bool = True
    send_invites: bool = True

    # ---- time helpers -------------------------------------------------
    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def start_dt(self) -> datetime | None:
        if not (self.date and self.start_time):
            return None
        return datetime.fromisoformat(f"{self.date}T{self.start_time}").replace(tzinfo=self.tz)

    def end_dt(self) -> datetime | None:
        start = self.start_dt()
        if not start:
            return None
        if self.end_time:
            end = datetime.fromisoformat(f"{self.date}T{self.end_time}").replace(tzinfo=self.tz)
            if end <= start:
                end += timedelta(days=1)
            return end
        if self.duration_minutes:
            return start + timedelta(minutes=self.duration_minutes)
        return None

    def has_duration(self) -> bool:
        return bool(self.end_time or self.duration_minutes)

    def minutes(self) -> int | None:
        s, e = self.start_dt(), self.end_dt()
        return int((e - s).total_seconds() // 60) if s and e else None

    # ---- people -------------------------------------------------------
    def invite_emails(self) -> list[str]:
        out: list[str] = []
        for a in self.attendees:
            if a.skipped:
                continue
            for e in a.emails:
                if e not in out:
                    out.append(e)
        return out

    def effective_title(self) -> str:
        if self.title:
            return self.title
        names = [a.pretty_name() for a in self.attendees if a.name]
        if not names:
            return "Meeting"
        if len(names) == 1:
            a = next(a for a in self.attendees if a.name)
            return f"{names[0]} meeting" if a.is_group else f"Meeting with {names[0]}"
        return "Meeting with " + ", ".join(names[:-1]) + " & " + names[-1]

    # ---- (de)serialisation for the LLM --------------------------------
    def to_llm_dict(self) -> dict:
        return {
            "title": self.title,
            "date": self.date,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_minutes": self.duration_minutes,
            "time_hint": self.time_hint,
            "attendees": [{"name": a.name, "emails": a.emails} for a in self.attendees],
            "description": self.description,
            "timezone": self.timezone,
            "add_meet": self.add_meet,
            "send_invites": self.send_invites,
        }

    def copy(self) -> "Meeting":
        return deepcopy(self)


# ---- formatting -------------------------------------------------------------

def fmt_time(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def fmt_date(dt: datetime | date) -> str:
    return f"{dt.strftime('%A')}, {dt.day} {dt.strftime('%B %Y')}"


def fmt_duration(minutes: int | None) -> str:
    if not minutes:
        return ""
    h, m = divmod(minutes, 60)
    if h and m:
        return f"{h} h {m} min"
    if h:
        return f"{h} hour" + ("s" if h > 1 else "")
    return f"{m} min"
