"""Conversation manager: works out what is missing, asks one thing at a time,
handles conflicts and the final yes/no. It never touches the browser itself;
it returns actions ("ready", "book") that agent.py carries out."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .contacts import Contacts
from .models import DEFAULT_TZ, Meeting, emails_user_said, extract_emails, fmt_date, fmt_time
from .rules import Ctx

YES_RE = re.compile(r"^\s*(?:y|yes|yeah|yep|yup|sure|ok|okay|k|confirm(?:ed)?|go ahead|do it|book it|"
                    r"create it|schedule it|sounds good|looks good|correct|right|perfect|fine|haan|han|ha|ji|"
                    r"please do|send it|send)\b", re.I)
NO_RE = re.compile(r"^\s*(?:n|no|nope|nah|not yet|wait|hold on)\b", re.I)
CANCEL_RE = re.compile(r"^\s*(?:cancel|never ?mind|forget it|stop|abort|scrap (?:it|that))\b", re.I)
SKIP_RE = re.compile(r"\b(?:skip|no email|don'?t (?:have|know)|not sure|no idea|leave (?:it|him|her|them) out|"
                     r"don'?t invite)\b", re.I)
NOBODY_RE = re.compile(r"^\s*(?:no(?: ?one)?|nobody|none|just me|only me|myself|no attendees|no guests)\b", re.I)
KEEP_RE = re.compile(r"\b(?:keep(?: it)?|book (?:it )?anyway|anyway|ignore (?:it|that|the conflict)|"
                     r"that'?s fine|it'?s fine|doesn'?t matter|double[- ]book)\b", re.I)
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3}


@dataclass
class Reply:
    text: str
    action: str | None = None        # None | "ready" | "book" | "cancelled"


@dataclass
class Busy:
    start: datetime
    end: datetime
    title: str


def day_phrase(d: date, today: date) -> str:
    if d == today:
        return "today"
    if d == today + timedelta(days=1):
        return "tomorrow"
    if 0 < (d - today).days < 7:
        return f"on {d.strftime('%A')}"
    return f"on {d.strftime('%A')}, {d.day} {d.strftime('%B')}"


class Dialogue:
    def __init__(self, nlu, contacts: Contacts, tz: str = DEFAULT_TZ, now_fn=None):
        self.nlu, self.contacts, self.tz = nlu, contacts, tz
        self.now_fn = now_fn or (lambda: datetime.now(ZoneInfo(self.tz)))
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.meeting = Meeting(timezone=self.tz)
        self.pending: str | None = None
        self.pending_idx: int | None = None
        self.last_question: str | None = None
        self.user_texts: list[str] = []
        self.suggestions: list[datetime] = []
        self.conflicts_ok = False

    @property
    def now(self) -> datetime:
        return self.now_fn()

    @property
    def active(self) -> bool:
        return bool(self.user_texts)

    def _ask(self, question: str, pending: str) -> Reply:
        self.pending, self.last_question = pending, question
        return Reply(question)

    # ------------------------------------------------------------------ main entry
    def handle(self, text: str) -> Reply:
        text = (text or "").strip()
        if not text:
            return Reply("Sorry, I didn't catch that.")
        if CANCEL_RE.match(text) and len(text.split()) <= 4:
            had = self.active
            self.reset()
            return Reply("Okay, cancelled. Nothing was booked." if had else "Okay.", "cancelled")

        self.user_texts.append(text)
        m, p, words = self.meeting, self.pending, len(text.split())

        if p == "confirm":
            if YES_RE.match(text) and words <= 5:
                return Reply("", "book")
            if NO_RE.match(text) and words <= 3:
                return self._ask("No problem. What should I change? (or say 'cancel')", "edit")

        elif p == "conflict":
            if KEEP_RE.search(text):
                self.conflicts_ok = True
                return self._next()
            pick = self._pick_suggestion(text)
            if pick is not None:
                old_minutes = m.minutes()
                m.date, m.start_time = pick.date().isoformat(), pick.strftime("%H:%M")
                m.end_time, m.duration_minutes = None, old_minutes
                self.conflicts_ok = True                 # slot came from the free list
                return self._next()

        elif p == "duration":
            if YES_RE.match(text) and words <= 4:
                m.duration_minutes, m.end_time = 30, None
                return self._next()
            if NO_RE.match(text) and words <= 2:
                return self._ask("How long should it be, then?", "duration")

        elif p == "email" and self.pending_idx is not None and self.pending_idx < len(m.attendees):
            a = m.attendees[self.pending_idx]
            emails = extract_emails(text, spoken=True)
            if emails:
                if a.is_group:
                    a.emails = emails
                else:
                    a.emails = [emails[0]]
                    rest = emails[1:]
                    for other in m.attendees:          # extra addresses go to the next people waiting
                        if rest and not other.emails and not other.skipped and other is not a:
                            other.emails = [rest.pop(0)]
                return self._next()
            if SKIP_RE.search(text):
                a.skipped = True
                return self._next()

        elif p == "attendees" and NOBODY_RE.match(text) and words <= 4:
            m.no_attendees = True
            return self._next()

        # everything else: let the NLU (LLM or rules) update the draft
        old = m.copy()
        ctx = Ctx(now=self.now, expecting=p, last_question=self.last_question,
                  allowed_emails=emails_user_said(self.user_texts) |
                  {e for a in m.attendees if a.from_contacts for e in a.emails})
        new = self.nlu.update(m, text, ctx)
        self._after_update(old, new)
        self.meeting = new

        if p == "conflict" and (new.date, new.start_time) == (old.date, old.start_time):
            return self._ask("Pick one of the numbered times, tell me another time, "
                             "or say 'keep it' to book the original time anyway.", "conflict")
        return self._next()

    def _after_update(self, old: Meeting, new: Meeting):
        if (old.date, old.start_time, old.end_time, old.duration_minutes, old.timezone) != \
           (new.date, new.start_time, new.end_time, new.duration_minutes, new.timezone):
            self.conflicts_ok = False
        # moving the start keeps the length ("make it 4 PM" shouldn't break a 3-3:30 meeting)
        if old.start_time and new.start_time != old.start_time and new.end_time == old.end_time and old.end_time:
            new.duration_minutes, new.end_time = old.minutes(), None

    def _pick_suggestion(self, text: str) -> datetime | None:
        if not self.suggestions:
            return None
        m = re.match(r"^\s*(?:option\s*|number\s*|#)?([1-9])\s*\.?\s*$", text, re.I)
        n = int(m[1]) if m else next((v for k, v in ORDINALS.items() if re.search(rf"\b{k}\b", text, re.I)), None)
        if n and 1 <= n <= len(self.suggestions):
            return self.suggestions[n - 1]
        return None

    # ------------------------------------------------------------------ what's missing?
    def _next(self) -> Reply:
        m, now = self.meeting, self.now
        today = now.astimezone(m.tz).date()

        for a in m.attendees:                               # fill emails from contacts.json
            if a.name and not a.emails and not a.skipped:
                found = self.contacts.lookup(a.name)
                if found:
                    a.emails, a.from_contacts = found, True

        sure = "Sure! " if len(self.user_texts) == 1 else ""
        if not m.date and not m.start_time:
            return self._ask(f"{sure}What date and time should I schedule the meeting?", "datetime")
        if not m.date:
            return self._ask(f"{sure}Which date should it be on?", "date")
        d = date.fromisoformat(m.date)
        if d < today:
            m.date = None
            return self._ask(f"{fmt_date(d)} is in the past. Which date should I use?", "date")
        if not m.start_time:
            when = day_phrase(d, today)
            if m.time_hint:
                part = m.time_hint
                if when == "today":
                    q = "What time tonight?" if part in ("night", "tonight") else f"What time this {part}?"
                else:
                    q = f"What time {when} {'night' if part == 'tonight' else part}?"
            else:
                q = f"{sure}What time {when}?"
            return self._ask(q, "time")
        if m.start_dt() < now:
            m.start_time = None
            return self._ask("That time has already passed. What time should I use instead?", "time")
        if not m.has_duration():
            return self._ask("How long should the meeting be? I'd suggest 30 minutes. Is that okay?", "duration")
        if not m.attendees and not m.no_attendees:
            return self._ask("Who should I invite? Give me names or email addresses, or say 'no one'.",
                             "attendees")
        for i, a in enumerate(m.attendees):
            if not a.emails and not a.skipped:
                self.pending_idx = i
                if a.is_group:
                    q = f"What are the email addresses for the {a.name}? (separate them with commas)"
                elif a.is_role:
                    q = f"What is your {a.name}'s email address so I can invite them?"
                else:
                    q = f"What is {a.name}'s email address so I can invite them?"
                return self._ask(q + "  (or say 'skip')", "email")
        self.pending = None
        return Reply("", "ready")

    # ------------------------------------------------------------------ prompts used by agent.py
    def conflict_prompt(self, clashes: list[Busy], suggestions: list[datetime]) -> Reply:
        m = self.meeting
        self.suggestions = suggestions
        tz = m.tz
        clash_txt = "; ".join(
            f"“{c.title or 'Busy'}” ({fmt_time(c.start.astimezone(tz))} – {fmt_time(c.end.astimezone(tz))})"
            for c in clashes)
        lines = [f"Heads up: {fmt_time(m.start_dt())} – {fmt_time(m.end_dt())} clashes with {clash_txt}."]
        if suggestions:
            mins = m.minutes()
            lines.append("Free slots that day:")
            for i, s in enumerate(suggestions, 1):
                lines.append(f"  {i}) {fmt_time(s)} – {fmt_time(s + timedelta(minutes=mins))}")
            lines.append("Pick a number, give me another time, or say 'keep it' to book the original time anyway.")
        else:
            lines.append("I couldn't find a free slot of the same length that day (9 AM – 9 PM). "
                         "Give me another date/time, or say 'keep it' to book anyway.")
        self.pending, self.last_question = "conflict", lines[-1]
        return Reply("\n".join(lines))

    def confirm_prompt(self, summary: str) -> Reply:
        m = self.meeting
        q = ("Should I create this meeting and send the invitations?"
             if m.invite_emails() and m.send_invites else "Should I create this meeting?")
        self.pending, self.last_question = "confirm", q
        return Reply(f"{summary}\n\n{q}")


def suggest_slots(busy: list[Busy], start: datetime, end: datetime, now: datetime,
                  day_start: int = 9, day_end: int = 21, count: int = 3) -> list[datetime]:
    """Free slots of the same length on the same day, nearest to the requested time first."""
    length = end - start
    tz = start.tzinfo
    cursor = start.replace(hour=day_start, minute=0, second=0, microsecond=0)
    last = start.replace(hour=day_end, minute=0, second=0, microsecond=0)
    free = []
    while cursor + length <= last:
        slot_end = cursor + length
        if cursor > now and cursor != start and not any(b.start < slot_end and b.end > cursor for b in busy):
            free.append(cursor)
        cursor += timedelta(minutes=30)
    free.sort(key=lambda s: abs((s - start).total_seconds()))
    return sorted(free[:count], key=lambda s: s.astimezone(tz))
