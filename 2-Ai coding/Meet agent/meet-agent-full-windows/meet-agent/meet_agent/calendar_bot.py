"""Drives the Google Calendar *website* in a real Chrome window with Playwright.

No Calendar API, no connectors: it opens calendar.google.com, reads your day to find
conflicts, opens Calendar's own "new event" page, fills/verifies the form, turns on
Google Meet, clicks Save, answers the "send invitations?" dialog, then re-opens the
saved event to confirm it exists and to read the real Meet link.
"""
from __future__ import annotations

import functools
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from playwright.sync_api import Error as PWError
from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

from .dialogue import Busy
from .models import EMAIL_RE, Meeting

CAL_HOME = "https://calendar.google.com/calendar/u/0"
CAL_NEW_EVENT = "https://calendar.google.com/calendar/render"
MEET_CODE_RE = re.compile(r"meet\.google\.com/([a-z]{3}-[a-z]{4}-[a-z]{3})")
# event chips carry an accessible description such as
# "8:10pm to 9:15pm, Flight to Coimbatore, Nithin, Accepted, Location: Chennai, 4 December 2026"
CHIP_RE = re.compile(r"^\s*(\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)?)\s+to\s+(\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)?)\s*,\s*([^,]*)",
                     re.I)


class CalendarError(Exception):
    """Something went wrong in the browser. The message is safe to show to the user."""


@dataclass
class Prepared:
    form: dict = field(default_factory=dict)
    meet_link: str | None = None


@dataclass
class SaveResult:
    verified: bool
    meet_link: str | None
    invites_sent: bool


def _clock(s: str):
    m = re.match(r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?$", s.strip().lower())
    return int(m[1]), int(m[2] or 0), m[3]


def _h24(h: int, ampm: str | None) -> int:
    if ampm == "pm":
        return h if h == 12 else h + 12
    if ampm == "am":
        return 0 if h == 12 else h
    return h


def parse_chip(text: str, day: date, tz: ZoneInfo) -> Busy | None:
    """Turn an event chip's text into a busy slot. All-day and declined events are ignored."""
    if re.search(r"\bDeclined\b", text):
        return None
    m = CHIP_RE.match(text)
    if not m:
        return None
    h1, m1, a1 = _clock(m[1])
    h2, m2, a2 = _clock(m[2])
    end_h = _h24(h2, a2)
    if a1 is None and a2:
        start_h = _h24(h1, a2)
        if start_h * 60 + m1 > end_h * 60 + m2:
            start_h = _h24(h1, "am" if a2 == "pm" else "pm")
    else:
        start_h = _h24(h1, a1)
    start = datetime.combine(day, dtime(start_h % 24, m1), tzinfo=tz)
    end = datetime.combine(day, dtime(end_h % 24, m2), tzinfo=tz)
    if end <= start:
        end += timedelta(days=1)
    return Busy(start=start, end=end, title=m[3].strip())


def _utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _guard(fn):
    """Turn raw Playwright failures into short, readable CalendarErrors."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except CalendarError:
            raise
        except PWTimeout as e:
            shot = self._shot("timeout")
            raise CalendarError(f"Google Calendar took too long to respond. Screenshot: {shot}") from e
        except PWError as e:
            msg = str(e).splitlines()[0][:200]
            if "closed" in msg.lower():
                raise CalendarError("the browser window was closed. Restart the agent to reopen it.") from e
            raise CalendarError(f"browser error: {msg}") from e
    return wrapper


class CalendarBot:
    def __init__(self, profile_dir: Path, headless: bool = False, channel: str | None = None,
                 cdp_url: str | None = None, calendar_tz: str = "Asia/Kolkata",
                 expected_account: str | None = None, debug_dir: Path = Path("debug"), log=print):
        self.profile_dir = Path(profile_dir).expanduser()
        self.headless, self.channel, self.cdp_url = headless, channel, cdp_url
        self.display_tz = ZoneInfo(calendar_tz)
        self.expected_account = expected_account
        self.debug_dir = Path(debug_dir)
        self.log = log
        self.pw = self.browser = self.ctx = self.page = self.edit = None
        self.edit_url = None
        self.account: str | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.pw = sync_playwright().start()
        if self.cdp_url:
            try:
                self.browser = self.pw.chromium.connect_over_cdp(self.cdp_url)
            except PWError as e:
                raise CalendarError(f"couldn't connect to Chrome at {self.cdp_url}. "
                                    "Start it with ./start_chrome.sh first.") from e
            self.ctx = self.browser.contexts[0] if self.browser.contexts else self.browser.new_context()
        else:
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            last = None
            for ch in ([self.channel] if self.channel else ["chrome", "msedge", None]):
                try:
                    opts = dict(user_data_dir=str(self.profile_dir), headless=self.headless, no_viewport=True,
                                args=["--disable-blink-features=AutomationControlled"],
                                ignore_default_args=["--enable-automation"])
                    if ch and ch != "chromium":
                        opts["channel"] = ch
                    self.ctx = self.pw.chromium.launch_persistent_context(**opts)
                    break
                except PWError as e:
                    last = e
                    if "already in use" in str(e) or "ProcessSingleton" in str(e):
                        raise CalendarError("the agent's Chrome profile is already open in another window. "
                                            "Close that window (or the other agent) and try again.") from e
            else:
                raise CalendarError(f"couldn't launch a browser ({str(last).splitlines()[0]}). "
                                    "Install Google Chrome, or run:  playwright install chromium")
        self.ctx.set_default_timeout(20_000)
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def close(self):
        for closer in (lambda: self.ctx.close() if not self.cdp_url else None,
                       lambda: self.browser.close() if self.browser else None,
                       lambda: self.pw.stop()):
            try:
                closer()
            except Exception:
                pass

    def _ensure_page(self):
        if self.page is None or self.page.is_closed():
            self.page = self.ctx.new_page()

    @staticmethod
    def _on_calendar(url: str) -> bool:
        return url.startswith("https://calendar.google.com/calendar")

    def _shot(self, name: str) -> str:
        page = self.edit if self.edit and not self.edit.is_closed() else self.page
        try:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            path = self.debug_dir / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.png"
            page.screenshot(path=str(path))
            return str(path)
        except Exception:
            return "(screenshot unavailable)"

    # ------------------------------------------------------------------ sign-in
    @_guard
    def ensure_signed_in(self, wait_seconds: int = 300) -> str | None:
        self._ensure_page()
        p = self.page
        try:
            p.goto(f"{CAL_HOME}/r", wait_until="domcontentloaded", timeout=45_000)
        except PWTimeout as e:
            raise CalendarError("Google Calendar didn't load. Check your internet connection.") from e
        if not self._on_calendar(p.url):
            if self.headless:
                raise CalendarError("you're not signed in. Run once without --headless and sign in.")
            p.bring_to_front()
            self.log("Please sign in to your Google account in the Chrome window that just opened. "
                     "I'll wait here (up to 5 minutes)...")
            try:
                p.wait_for_url(re.compile(r"^https://calendar\.google\.com/calendar/"), timeout=wait_seconds * 1000)
            except PWTimeout as e:
                raise CalendarError("timed out waiting for Google sign-in.") from e
        p.wait_for_selector('[role="main"]', timeout=45_000)
        self.account = self._read_account(p)
        if self.expected_account and self.account and self.account.lower() != self.expected_account.lower():
            raise CalendarError(f"the browser is signed in as {self.account}, not {self.expected_account}. "
                                "Switch accounts in that Chrome window and restart.")
        return self.account

    @staticmethod
    def _read_account(p) -> str | None:
        try:
            label = p.locator('[aria-label^="Google Account"]').first.get_attribute("aria-label", timeout=10_000)
            m = EMAIL_RE.search(label or "")
            return m[0] if m else None
        except Exception:
            return None

    # ------------------------------------------------------------------ reading the calendar
    def _open_day(self, day: date):
        self._ensure_page()
        p = self.page
        p.goto(f"{CAL_HOME}/r/day/{day.year}/{day.month}/{day.day}", wait_until="domcontentloaded",
               timeout=45_000)
        if not self._on_calendar(p.url):
            raise CalendarError("Google signed you out. Sign in again in the Chrome window, then retry.")
        p.wait_for_selector('[role="main"]', timeout=45_000)
        p.wait_for_timeout(2500)          # let the event chips render
        return p

    @_guard
    def busy_slots(self, day: date) -> list[Busy]:
        p = self._open_day(day)
        texts = p.eval_on_selector_all("[data-eventid]", "els => els.map(e => e.textContent || '')")
        slots, seen = [], set()
        for t in texts:
            b = parse_chip(t, day, self.display_tz)
            if b and (b.start, b.end, b.title) not in seen:
                seen.add((b.start, b.end, b.title))
                slots.append(b)
        return slots

    # ------------------------------------------------------------------ creating the event
    def discard(self):
        """Close the unsaved event form (nothing is created)."""
        if self.edit and not self.edit.is_closed():
            try:
                self.edit.close(run_before_unload=False)
            except Exception:
                pass
        self.edit = None

    @_guard
    def prepare(self, m: Meeting) -> Prepared:
        """Open Calendar's new-event page with the details, verify them, and switch on Google Meet."""
        self.discard()
        start, end = m.start_dt(), m.end_dt()
        title = m.effective_title()
        emails = m.invite_emails()
        params = {"action": "TEMPLATE", "text": title, "dates": f"{_utc(start)}/{_utc(end)}",
                  "ctz": m.timezone}
        if m.description:
            params["details"] = m.description
        if emails:
            params["add"] = ",".join(emails)

        p = self.ctx.new_page()
        self.edit = p
        p.goto(f"{CAL_NEW_EVENT}?{urlencode(params, safe='@,/')}", wait_until="domcontentloaded",
               timeout=45_000)
        title_box = p.locator('input[aria-label="Title"]').first
        try:
            title_box.wait_for(state="visible", timeout=30_000)
        except PWTimeout as e:
            if not self._on_calendar(p.url):
                raise CalendarError("Google asked to sign in again. Sign in in the Chrome window and retry.") from e
            raise CalendarError(f"the new-event page didn't open. Screenshot: {self._shot('event-page')}") from e

        # 1) title
        self.edit_url = p.url
        if title_box.input_value().strip() != title:
            title_box.fill(title)
        # 2) guests: anything the URL didn't add gets typed into the Guests box
        html = p.content().lower()
        missing = [e for e in emails if e not in html]
        if missing:
            box = p.locator('input[aria-label="Guests"]').first
            for e in missing:
                box.click()
                box.fill(e)
                box.press("Enter")
                p.wait_for_timeout(500)
            html = p.content().lower()
            still = [e for e in emails if e not in html]
            if still:
                raise CalendarError(f"couldn't add these guests: {', '.join(still)}")
        # 3) read back what the form shows, so the user can check it
        form = {}
        for label in ("Start date", "Start time", "End date", "End time"):
            try:
                form[label] = p.locator(f'input[aria-label="{label}"]').first.input_value(timeout=3000)
            except Exception:
                form[label] = ""
        # 4) video conferencing
        link = self._ensure_meet(p) if m.add_meet else self._remove_meet(p)
        return Prepared(form=form, meet_link=link)

    def _meet_link_in(self, scope) -> str | None:
        """The Meet link shown in a page or dialog: a 'Join with Google Meet' link first, then visible text."""
        try:
            hrefs = scope.locator('a[href*="meet.google.com/"]').evaluate_all("els => els.map(e => e.href)")
            for h in hrefs:
                m = MEET_CODE_RE.search(h)
                if m:
                    return f"https://meet.google.com/{m[1]}"
            text = scope.locator("body").inner_text() if hasattr(scope, "goto") else scope.inner_text()
            m = MEET_CODE_RE.search(text)
            return f"https://meet.google.com/{m[1]}" if m else None
        except Exception:
            return None

    @staticmethod
    def _click_if_visible(locator) -> bool:
        try:
            if locator.count() and locator.first.is_visible():
                locator.first.click()
                return True
        except Exception:
            pass
        return False

    def _ensure_meet(self, p, wait_seconds: int = 25) -> str | None:
        link = self._meet_link_in(p)
        if link:
            return link
        has_conference = p.locator('button[aria-label="Remove conference"]')
        if not (has_conference.count() and has_conference.first.is_visible()):
            added = (self._click_if_visible(p.locator("#xAddRtcSel"))
                     or self._click_if_visible(p.get_by_role("button", name=re.compile(r"Add Google Meet", re.I)))
                     or self._click_if_visible(p.get_by_role("button", name=re.compile(r"^Google Meet", re.I))))
            if not added:   # accounts with Zoom etc. show an "Add video conferencing" menu
                if self._click_if_visible(p.get_by_role("button", name=re.compile(r"video conferencing", re.I))):
                    p.wait_for_timeout(500)
                    added = self._click_if_visible(p.get_by_role("menuitem", name=re.compile(r"Google Meet", re.I)))
            if not added:
                raise CalendarError(f"couldn't find the Google Meet button. Screenshot: {self._shot('no-meet-button')}")
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            link = self._meet_link_in(p)
            if link:
                return link
            p.wait_for_timeout(1000)
        return None     # Meet is attached; the link will be read from the saved event

    def _remove_meet(self, p) -> None:
        self._click_if_visible(p.locator('button[aria-label="Remove conference"]'))
        return None

    @_guard
    def save(self, m: Meeting) -> SaveResult:
        p = self.edit
        if p is None or p.is_closed():
            raise CalendarError("the event form isn't open any more.")
        p.bring_to_front()
        form_link = self._meet_link_in(p) if m.add_meet else None
        if not self._click_if_visible(p.locator('button[aria-label="Save"]')):
            p.get_by_role("button", name="Save", exact=True).first.click(timeout=10_000)

        saved = invites_sent = False
        deadline = time.time() + 45
        answer = re.compile(r"^Send$" if m.send_invites else r"^Don.t send$", re.I)
        while time.time() < deadline:
            if p.url != self.edit_url and "eventedit" not in p.url and self._on_calendar(p.url):
                saved = True
                break
            if self._click_if_visible(p.get_by_role("button", name=answer)):
                invites_sent = m.send_invites
            self._click_if_visible(p.get_by_role("button", name=re.compile(
                r"^(?:Invite external guests|Send anyway|Continue)$", re.I)))
            p.wait_for_timeout(500)
        if not saved:
            raise CalendarError(f"Google Calendar never confirmed the save. Screenshot: {self._shot('save')}")
        self.discard()
        verified, link = self._verify(m)
        return SaveResult(verified=verified, meet_link=link or form_link, invites_sent=invites_sent)

    def _verify(self, m: Meeting) -> tuple[bool, str | None]:
        """Find the saved event on the calendar grid and read its Meet link from the event card."""
        start = m.start_dt().astimezone(self.display_tz)
        title = m.effective_title().lower()
        for _ in range(3):
            try:
                p = self._open_day(start.date())
                p.bring_to_front()
                chips = p.locator("[data-eventid]")
                for i in range(chips.count()):
                    chip = chips.nth(i)
                    text = chip.text_content() or ""
                    slot = parse_chip(text, start.date(), self.display_tz)
                    if slot and slot.start == start and title in text.lower():
                        link = None
                        if m.add_meet:
                            chip.click()
                            dialog = p.locator('[role="dialog"]').first
                            for _ in range(10):
                                link = self._meet_link_in(dialog) if dialog.count() else self._meet_link_in(p)
                                if link:
                                    break
                                p.wait_for_timeout(800)
                            p.keyboard.press("Escape")
                        return True, link
            except (PWError, CalendarError):
                pass
            time.sleep(1.5)
        return False, None
