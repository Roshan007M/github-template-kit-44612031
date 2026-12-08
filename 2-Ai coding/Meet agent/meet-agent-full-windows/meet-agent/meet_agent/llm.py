"""LLM-powered understanding of meeting requests (Gemini, Claude, OpenAI or a local Ollama model).

The LLM only extracts details into JSON. Every value it returns is validated here, and any
email address the user never actually said is thrown away, so the model can't invent invitees.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import requests

from .models import Attendee, Meeting
from .rules import Ctx, RuleNLU

SYSTEM = ("You turn chat messages into a structured Google Calendar meeting draft for a scheduling "
          "assistant. Reply with a single JSON object and nothing else.")

PROMPT = """Current local time: {now} ({tz})
Calendar for the next two weeks:
{days}

Current meeting draft:
{draft}

The assistant's last question: {question}
The user's new message: {text}

Return the complete updated draft as JSON with exactly these keys:
{{"title": string|null, "date": "YYYY-MM-DD"|null, "start_time": "HH:MM"|null, "end_time": "HH:MM"|null,
 "duration_minutes": integer|null, "time_hint": string|null,
 "attendees": [{{"name": string|null, "emails": [string]}}],
 "description": string|null, "timezone": string, "add_meet": boolean, "send_invites": boolean}}

Rules:
- Start from the current draft. Change only what the new message adds or changes. If it simply answers the assistant's last question, fill in that field.
- Resolve relative dates with the calendar above. A bare weekday, "this <weekday>" or "next <weekday>" means the first such day after today.
- Times are 24-hour HH:MM in the meeting's timezone. If the user gives only a part of the day ("evening", "morning") put that word in time_hint and leave start_time null. A bare hour with no am/pm: 8-11 means morning, 12-7 means afternoon/evening.
- Set duration_minutes only when the user states a length ("30-minute" = 30, "an hour" = 60, "half an hour" = 30) and end_time only when they state an end time. Never guess a length.
- attendees are the people to invite, not the user ("me", "I"). A group such as "project team" is ONE attendee named after the group. Keep titles like "Dr." in names. Use lower case for roles ("professor") and normal capitalisation for real names ("John").
- NEVER invent or guess an email address. Use only addresses the user typed or spelled out ("john at gmail dot com" = john@gmail.com). If the assistant just asked for a person's email, attach the address(es) in the reply to that person. If the user removes someone, drop them.
- title: a short title when the user gives a topic or a name for the meeting ("about the budget" -> "Budget discussion"); otherwise keep the current value (it may stay null).
- description: only agenda or notes the user gave.
- timezone: an IANA name. Change it only if the user names a timezone (IST -> Asia/Kolkata, PST -> America/Los_Angeles, GMT -> UTC).
- add_meet stays true unless the user says no video call / in person. send_invites stays true unless the user says not to send invitations."""


# ------------------------------------------------------------------ providers

class LLMClient:
    name = "llm"

    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, key: str, model: str | None = None):
        self.key = key
        self.models = [m for m in [model, "gemini-3.5-flash", "gemini-flash-latest", "gemini-2.5-flash"] if m]

    def complete(self, system, user):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        last = None
        for model in list(self.models):
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
                json=body, timeout=40)
            if r.status_code == 404:                     # retired model name: try the next one
                last = f"model {model} not found"
                self.models.remove(model)
                continue
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
        raise RuntimeError(f"Gemini: {last}")


class AnthropicClient(LLMClient):
    name = "claude"

    def __init__(self, key: str, model: str | None = None):
        self.key, self.model = key, model or "claude-haiku-5-5"

    def complete(self, system, user):
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": 1000, "system": system,
                  "messages": [{"role": "user", "content": user}]},
            timeout=40)
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, key: str, model: str | None = None):
        self.key, self.model = key, model or "gpt-4.1-mini"

    def complete(self, system, user):
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.model, "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]},
            timeout=40)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class OllamaClient(LLMClient):
    name = "ollama"

    def __init__(self, model: str, host: str | None = None):
        self.model, self.host = model, (host or "http://localhost:11434").rstrip("/")

    def complete(self, system, user):
        r = requests.post(f"{self.host}/api/chat", json={
            "model": self.model, "stream": False, "format": "json",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]


def make_client(provider: str | None = None) -> LLMClient | None:
    """Pick a provider from LLM_PROVIDER or from whichever API key is set. None = rule-based mode."""
    p = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    gem = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    ant = os.getenv("ANTHROPIC_API_KEY")
    oai = os.getenv("OPENAI_API_KEY")
    if p in ("rules", "none", "off"):
        return None
    if p == "gemini" or (not p and gem):
        if not gem:
            raise SystemExit("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set.")
        return GeminiClient(gem, os.getenv("GEMINI_MODEL"))
    if p in ("anthropic", "claude") or (not p and ant):
        if not ant:
            raise SystemExit("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
        return AnthropicClient(ant, os.getenv("ANTHROPIC_MODEL"))
    if p == "openai" or (not p and oai):
        if not oai:
            raise SystemExit("LLM_PROVIDER=openai but OPENAI_API_KEY is not set.")
        return OpenAIClient(oai, os.getenv("OPENAI_MODEL"))
    if p == "ollama" or (not p and os.getenv("OLLAMA_MODEL")):
        return OllamaClient(os.getenv("OLLAMA_MODEL", "llama3.2"), os.getenv("OLLAMA_HOST"))
    if p:
        raise SystemExit(f"Unknown LLM_PROVIDER '{p}'. Use gemini, anthropic, openai, ollama or rules.")
    return None


# ------------------------------------------------------------------ JSON -> Meeting

def parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        raise ValueError(f"no JSON object in LLM reply: {raw[:200]!r}")
    return json.loads(raw[start:end + 1])


def _s(v) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() else None


def _hhmm(v) -> str | None:
    if not isinstance(v, str):
        return None
    m = re.match(r"^\s*(\d{1,2}):(\d{2})", v)
    if m and int(m[1]) < 24 and int(m[2]) < 60:
        return f"{int(m[1]):02d}:{m[2]}"
    return None


def apply_llm_result(base: Meeting, data: dict, allowed_emails: set[str], log=print) -> Meeting:
    """Merge the model's JSON into the draft, validating every field."""
    m = base.copy()

    m.title = _s(data.get("title")) or base.title

    d = _s(data.get("date"))
    if d:
        try:
            m.date = date.fromisoformat(d).isoformat()
        except ValueError:
            pass

    start = _hhmm(data.get("start_time"))
    if start:
        m.start_time = start
    end = _hhmm(data.get("end_time"))
    dur = data.get("duration_minutes")
    dur = int(dur) if isinstance(dur, (int, float)) and 5 <= dur <= 24 * 60 else None
    end_changed = bool(end) and end != base.end_time
    dur_changed = bool(dur) and dur != base.duration_minutes
    if end_changed or (end and not dur_changed):
        m.end_time, m.duration_minutes = end, None
    elif dur:
        m.duration_minutes, m.end_time = dur, None

    hint = _s(data.get("time_hint"))
    m.time_hint = None if m.start_time else (hint or base.time_hint)

    if isinstance(data.get("attendees"), list):
        people: list[Attendee] = []
        for item in data["attendees"]:
            if not isinstance(item, dict):
                continue
            name = _s(item.get("name"))
            raw = item.get("emails") or ([item["email"]] if _s(item.get("email")) else [])
            emails = []
            for e in raw if isinstance(raw, list) else []:
                e = str(e).strip().lower()
                if e in allowed_emails:
                    emails.append(e)
                else:
                    log(f"(ignored the address '{e}' because you never gave it to me)")
            if not name and not emails:
                continue
            a = Attendee(name=name, emails=emails)
            for old in base.attendees:                       # keep flags from earlier turns
                if (name and old.name and old.name.lower() == name.lower()) or set(old.emails) & set(emails):
                    a.skipped = old.skipped and not emails
                    if old.from_contacts and not emails:
                        a.emails, a.from_contacts = list(old.emails), True
                    break
            people.append(a)
        m.attendees = people
        if people:
            m.no_attendees = False

    m.description = _s(data.get("description")) or base.description

    tz = _s(data.get("timezone"))
    if tz:
        try:
            ZoneInfo(tz)
            m.timezone = tz
        except Exception:
            pass

    if isinstance(data.get("add_meet"), bool):
        m.add_meet = data["add_meet"]
    if isinstance(data.get("send_invites"), bool):
        m.send_invites = data["send_invites"]
    return m


class LLMNLU:
    def __init__(self, client: LLMClient, fallback: RuleNLU | None = None, log=print, debug=False):
        self.client, self.fallback, self.log, self.debug = client, fallback or RuleNLU(), log, debug
        self.name = client.name
        self._warned = False

    def build_prompt(self, meeting: Meeting, text: str, ctx: Ctx) -> str:
        now = ctx.now
        days = []
        for i in range(15):
            d = now.date() + timedelta(days=i)
            tag = " (today)" if i == 0 else " (tomorrow)" if i == 1 else ""
            days.append(f"  {d.strftime('%a')} {d.isoformat()}{tag}")
        return PROMPT.format(
            now=now.strftime("%A %Y-%m-%d %H:%M"), tz=meeting.timezone, days="\n".join(days),
            draft=json.dumps(meeting.to_llm_dict(), indent=1),
            question=ctx.last_question or "(none, this is a new request)",
            text=json.dumps(text))

    def update(self, meeting: Meeting, text: str, ctx: Ctx) -> Meeting:
        try:
            raw = self.client.complete(SYSTEM, self.build_prompt(meeting, text, ctx))
            data = parse_json(raw)
            if self.debug:
                self.log(f"[{self.name}] {json.dumps(data)}")
        except Exception as e:  # network, quota, bad JSON ... fall back to rules for this turn
            if not self._warned or self.debug:
                self.log(f"(AI model unavailable: {str(e)[:160]} — using the built-in parser)")
                self._warned = True
            return self.fallback.update(meeting, text, ctx)
        return apply_llm_result(meeting, data, ctx.allowed_emails, self.log)
