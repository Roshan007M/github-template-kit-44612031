#!/usr/bin/env python3
"""AI Google Meet scheduling agent.

    python agent.py                                   # chat in the terminal
    python agent.py "Meeting with John tomorrow 3pm"  # start with a command
    python agent.py --voice                           # talk to it (press Enter, then speak)

It understands your request, asks only for what's missing, shows a summary, and after you say
yes it books the meeting on the Google Calendar website in a real Chrome window, adds Google
Meet, sends the invitations and gives you the actual Meet link.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent


def load_dotenv(path: Path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv(HERE / ".env")

from meet_agent.calendar_bot import CalendarBot, CalendarError, Prepared, SaveResult  # noqa: E402
from meet_agent.contacts import Contacts  # noqa: E402
from meet_agent.dialogue import Dialogue, Reply, suggest_slots  # noqa: E402
from meet_agent.llm import LLMNLU, make_client  # noqa: E402
from meet_agent.models import DEFAULT_TZ, Meeting, fmt_date, fmt_duration, fmt_time  # noqa: E402
from meet_agent.rules import RuleNLU  # noqa: E402
from meet_agent.voice import Voice  # noqa: E402

EXIT_WORDS = {"quit", "exit", "bye", "goodbye", "q", ":q"}


# ---------------------------------------------------------------------- terminal UI

class UI:
    def __init__(self, voice: Voice):
        self.voice = voice
        if platform.system() == "Windows":
            os.system("")                       # enable ANSI colours
        self.color = sys.stdout.isatty()

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def say(self, text: str, speak: str | None = None):
        if not text:
            return
        print(f"\n{self._c('1;36', 'Assistant:')} {text}")
        self.voice.say(speak if speak is not None else text)

    def status(self, text: str):
        print(self._c("2", f"  … {text}"))

    def warn(self, text: str):
        print(self._c("33", f"  ! {text}"))

    def ask(self) -> str | None:
        prompt = "You (Enter = speak, or type): " if self.voice.listen_enabled else "You: "
        typed = input("\n" + self._c("1;32", prompt)).strip()
        if typed or not self.voice.listen_enabled:
            return typed
        print(self._c("2", "  🎙  Listening... (just talk, I stop when you pause)"))
        try:
            heard = self.voice.listen()
        except Exception as e:
            self.warn(f"Microphone/speech problem: {e}")
            return None
        if not heard:
            self.status("I didn't catch that. Try again, or type it.")
            return None
        print(self._c("32", f"You (voice): {heard}"))
        return heard


def copy_to_clipboard(text: str) -> bool:
    cmds = {"Darwin": ["pbcopy"], "Windows": ["clip"]}.get(platform.system()) or (
        ["xclip", "-selection", "clipboard"] if shutil.which("xclip") else None)
    if not cmds:
        return False
    try:
        subprocess.run(cmds, input=text.encode(), check=True)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------- steps

def summary_text(m: Meeting, account: str | None, prep: Prepared) -> str:
    start, end = m.start_dt(), m.end_dt()
    people = ", ".join(a.display() for a in m.attendees) or "Nobody else (just you)"
    lines = [
        f"Meeting:   {m.effective_title()}",
        f"Date:      {fmt_date(start)}",
        f"Time:      {fmt_time(start)} – {fmt_time(end)}  ({fmt_duration(m.minutes())})",
        f"Timezone:  {m.timezone}",
        f"Attendees: {people}",
        f"Platform:  {'Google Meet' if m.add_meet else 'No video call'}",
    ]
    if m.description:
        lines.append(f"Notes:     {m.description}")
    lines.append(f"Calendar:  {account or 'your signed-in Google account'}")
    f = prep.form
    if f.get("Start time"):
        shown = f"{f.get('Start date')}, {f.get('Start time')} – {f.get('End time')}"
        ok = _hhmm(f.get("Start time")) in (None, start.strftime("%H:%M")) and \
            _hhmm(f.get("End time")) in (None, end.strftime("%H:%M"))
        lines.append(f"(Checked in Google Calendar's form: {shown} ✓)" if ok else
                     f"⚠️  Google Calendar's form shows {shown}, which doesn't match. Tell me what to fix "
                     "or check your Calendar time-zone setting.")
    return "\n".join(lines)


def _hhmm(text: str | None) -> str | None:
    """'4:00pm' / '16:00' -> '16:00' (None if it can't be read)."""
    import re
    m = re.match(r"\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", (text or "").lower())
    if not m:
        return None
    h, mins, ap = int(m[1]), int(m[2] or 0), m[3]
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mins:02d}"


def check_and_summarize(bot: CalendarBot, dlg: Dialogue, ui: UI) -> Reply:
    m = dlg.meeting
    start, end = m.start_dt(), m.end_dt()
    if not dlg.conflicts_ok:
        ui.status(f"Checking your calendar for {fmt_date(start)}...")
        try:
            busy = bot.busy_slots(start.astimezone(bot.display_tz).date())
        except CalendarError as e:
            ui.warn(f"I couldn't read your calendar to check for conflicts ({e}). Continuing without that check.")
            busy = []
        clashes = [b for b in busy if b.start < end and b.end > start]
        if clashes:
            return dlg.conflict_prompt(clashes, suggest_slots(busy, start, end, dlg.now))
        dlg.conflicts_ok = True
    ui.status("Filling in the new event in Google Calendar...")
    try:
        prep = bot.prepare(m)
    except CalendarError as e:
        dlg.pending = "edit"
        return Reply(f"I couldn't set up the event in Google Calendar: {e}\n"
                     "Nothing has been booked. Say 'try again' or 'cancel'.")
    return dlg.confirm_prompt(summary_text(m, bot.account, prep))


def book(bot: CalendarBot, dlg: Dialogue, ui: UI, contacts: Contacts) -> Reply:
    m = dlg.meeting
    ui.status("Saving the event" + (" and sending invitations..." if m.invite_emails() else "..."))
    try:
        res: SaveResult = bot.save(m)
    except CalendarError as e:
        bot.discard()
        dlg.reset()
        return Reply(f"⚠️  I couldn't confirm that the meeting was saved: {e}\n"
                     "I'm not counting it as booked. Please check Google Calendar before trying again.")

    for a in m.attendees:
        if a.name and a.emails and not a.from_contacts and contacts.remember(a.name, a.emails):
            ui.status(f"Saved {a.pretty_name()}'s email to contacts.json for next time.")

    start, end = m.start_dt(), m.end_dt()
    people = [a.display() for a in m.attendees if a.emails and not a.skipped]
    if not people:
        invite_line = "Nobody else (just you)"
    elif res.invites_sent:
        invite_line = ", ".join(people) + "  (invitations sent)"
    elif m.send_invites:
        invite_line = ", ".join(people) + "  (added as guests)"
    else:
        invite_line = ", ".join(people) + "  (added as guests, no invitation emails)"

    if not m.add_meet:
        meet_line = "not added (you asked for no video call)"
    elif res.meet_link:
        copied = copy_to_clipboard(res.meet_link)
        meet_line = f"{res.meet_link}" + ("   ← copied to your clipboard" if copied else "")
    else:
        meet_line = "attached, but Calendar hadn't shown the link yet. Open the event in Google Calendar to see it."

    confirmation = ("saved, and I found it on your calendar" if res.verified else
                    "saved (Calendar accepted it), but I couldn't spot it on the day view to double-check. "
                    "Please take a quick look")
    text = "\n".join([
        "✅ Your Google meeting has been successfully scheduled!",
        "",
        "Meeting Details:",
        f"- Title:      {m.effective_title()}",
        f"- Date:       {fmt_date(start)}",
        f"- Time:       {fmt_time(start)} – {fmt_time(end)} ({m.timezone})",
        f"- Attendees:  {invite_line}",
        f"- Google Meet link:",
        f"    {meet_line}",
        f"- Google Calendar: {confirmation}",
    ])
    dlg.reset()
    return Reply(text + "\n\nAnything else you'd like me to schedule?")


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="AI Google Meet scheduling agent (browser automation, no APIs).")
    ap.add_argument("command", nargs="*", help="optional first request, e.g. \"meeting with John tomorrow at 3pm\"")
    ap.add_argument("--voice", action="store_true", help="talk to the agent (it also speaks back)")
    ap.add_argument("--mute", action="store_true", help="with --voice: don't speak replies aloud")
    ap.add_argument("--speak", action="store_true", help="speak replies aloud (typing input)")
    ap.add_argument("--llm", help="gemini | anthropic | openai | ollama | rules (default: auto from .env)")
    ap.add_argument("--tz", default=os.getenv("MEETING_TZ", DEFAULT_TZ), help="default meeting timezone")
    ap.add_argument("--account", default=os.getenv("GOOGLE_ACCOUNT"), help="expected Google account email")
    ap.add_argument("--profile", default=os.getenv("CHROME_PROFILE", "~/.meet-agent/chrome-profile"),
                    help="Chrome profile folder the agent uses (stays signed in)")
    ap.add_argument("--browser", default=os.getenv("BROWSER_CHANNEL"), help="chrome | msedge | chromium")
    ap.add_argument("--cdp", default=os.getenv("CHROME_CDP_URL"),
                    help="attach to a Chrome started with ./start_chrome.sh, e.g. http://localhost:9222")
    ap.add_argument("--headless", action="store_true", help="hide the browser (only after you've signed in once)")
    ap.add_argument("--debug", action="store_true", help="show what the AI extracted on each turn")
    args = ap.parse_args()

    voice = Voice(listen=args.voice, speak=(args.voice and not args.mute) or args.speak)
    ui = UI(voice)

    client = make_client(args.llm)
    nlu = LLMNLU(client, RuleNLU(), log=ui.status, debug=args.debug) if client else RuleNLU()
    contacts = Contacts(HERE / "contacts.json")
    calendar_tz = os.getenv("CALENDAR_TZ", args.tz)
    bot = CalendarBot(profile_dir=Path(args.profile), headless=args.headless, channel=args.browser,
                      cdp_url=args.cdp, calendar_tz=calendar_tz, expected_account=args.account,
                      debug_dir=HERE / "debug", log=lambda s: ui.say(s))

    print(ui._c("1", "\n📅  AI Google Meet Scheduler"))
    ui.status(f"Understanding: {'AI model (' + nlu.name + ')' if client else 'built-in parser (add an API key in .env for smarter understanding)'}")
    ui.status(f"Default timezone: {args.tz}  •  now {datetime.now(ZoneInfo(args.tz)):%a %d %b, %I:%M %p}")
    ui.status("Opening Google Calendar in Chrome...")
    try:
        bot.start()
        account = bot.ensure_signed_in()
    except CalendarError as e:
        ui.say(f"I can't reach Google Calendar: {e}\nNothing was booked. Please fix that and run me again.")
        bot.close()
        sys.exit(1)
    ui.status(f"Signed in to Google Calendar as {account or 'your Google account'}")

    dlg = Dialogue(nlu, contacts, tz=args.tz)
    first = " ".join(args.command).strip()
    if not first:
        ui.say("Hi! What meeting would you like me to schedule?  (type 'quit' to exit)")

    try:
        while True:
            text = first or ui.ask()
            first = ""
            if text is None:
                continue
            if text.lower().strip(" .!") in EXIT_WORDS:
                break
            reply = dlg.handle(text)
            while reply is not None:
                if reply.action == "cancelled":
                    bot.discard()
                if reply.text:
                    is_final = reply.text.startswith("✅")
                    ui.say(reply.text, speak=reply.text.splitlines()[0] if is_final else None)
                if reply.action == "ready":
                    reply = check_and_summarize(bot, dlg, ui)
                elif reply.action == "book":
                    reply = book(bot, dlg, ui, contacts)
                else:
                    reply = None
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        bot.discard()
        bot.close()
        ui.say("Bye!")


if __name__ == "__main__":
    main()
