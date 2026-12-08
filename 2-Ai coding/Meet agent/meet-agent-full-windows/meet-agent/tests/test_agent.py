"""Offline tests: conversation flows (rule parser), LLM output sanitising, calendar-chip parsing.
Run:  python -m pytest -q   (or: python tests/test_agent.py)"""
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meet_agent.calendar_bot import parse_chip  # noqa: E402
from meet_agent.contacts import Contacts  # noqa: E402
from meet_agent.dialogue import Busy, Dialogue, suggest_slots  # noqa: E402
from meet_agent.llm import LLMNLU, LLMClient  # noqa: E402
from meet_agent.models import Meeting  # noqa: E402
from meet_agent.rules import RuleNLU  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 2, 14, 41, tzinfo=IST)          # Wednesday


def make(tmp, nlu=None, contacts=None):
    c = Contacts(Path(tmp) / "contacts.json")
    if contacts:
        for k, v in contacts.items():
            c.remember(k, v)
    return Dialogue(nlu or RuleNLU(), c, now_fn=lambda: NOW)


def run(dlg, *msgs):
    out = []
    for msg in msgs:
        out.append(dlg.handle(msg))
    return out


def test_john_tomorrow(tmp_path):
    d = make(tmp_path)
    r = run(d, "Schedule a meeting with John tomorrow at 3 PM")
    assert "30 minutes" in r[-1].text
    r = run(d, "yes")
    assert "John's email" in r[-1].text
    r = run(d, "john@example.com")
    assert r[-1].action == "ready"
    m = d.meeting
    assert (m.date, m.start_time, m.duration_minutes) == ("2026-12-03", "15:00", 30)
    assert m.invite_emails() == ["john@example.com"] and m.effective_title() == "Meeting with John"


def test_missing_datetime_like_spec(tmp_path):
    d = make(tmp_path)
    r = run(d, "Schedule a meeting with John.")
    assert r[-1].text == "Sure! What date and time should I schedule the meeting?"
    r = run(d, "Tomorrow at 3 PM.")
    assert "How long" in r[-1].text


def test_doctor_30min_spoken_email(tmp_path):
    d = make(tmp_path)
    r = run(d, "Book a 30-minute meeting with Dr. Meera Iyer.")
    assert "date and time" in r[-1].text
    r = run(d, "Friday at 11")
    assert "Dr. Meera Iyer's email" in r[-1].text, r[-1].text
    r = run(d, "meera dot iyer at gmail dot com")
    assert r[-1].action == "ready"
    m = d.meeting
    assert (m.date, m.start_time, m.duration_minutes) == ("2026-12-04", "11:00", 30)
    assert m.invite_emails() == ["meera.iyer@gmail.com"]
    assert m.effective_title() == "Meeting with Dr. Meera Iyer"


def test_next_monday_one_hour_no_attendees(tmp_path):
    d = make(tmp_path)
    r = run(d, "Schedule a meeting next Monday at 10 AM for one hour.")
    assert "Who should I invite" in r[-1].text
    r = run(d, "no one")
    assert r[-1].action == "ready"
    m = d.meeting
    assert (m.date, m.start_time, m.end_dt().strftime("%H:%M")) == ("2026-12-07", "10:00", "11:00")


def test_robotics_team_group_emails(tmp_path):
    d = make(tmp_path)
    r = run(d, "Create a Google Meet for the robotics team at 11")
    assert "Which date" in r[-1].text
    r = run(d, "tomorrow")
    assert "How long" in r[-1].text
    r = run(d, "45 minutes")
    assert "email addresses for the robotics team" in r[-1].text
    r = run(d, "a@x.com, b@y.org")
    assert r[-1].action == "ready"
    assert d.meeting.invite_emails() == ["a@x.com", "b@y.org"]
    assert d.meeting.start_time == "11:00" and d.meeting.effective_title() == "Robotics team meeting"


def test_vague_evening(tmp_path):
    d = make(tmp_path)
    r = run(d, "Book a call tomorrow evening")
    assert r[-1].text == "What time tomorrow evening?"
    run(d, "6")
    assert d.meeting.start_time == "18:00"


def test_professor_and_contacts(tmp_path):
    d = make(tmp_path, contacts={"professor": ["prof@uni.edu"]})
    run(d, "Set up a meeting with my professor next Wednesday at 4pm")
    r = run(d, "half an hour")
    assert r[-1].action == "ready"
    assert d.meeting.date == "2026-12-09" and d.meeting.invite_emails() == ["prof@uni.edu"]


def test_alex_send_invitation(tmp_path):
    d = make(tmp_path)
    run(d, "Create a meeting with Alex and send the invitation")
    assert [a.name for a in d.meeting.attendees] == ["Alex"] and d.meeting.send_invites


def test_past_time_and_confirm_edit(tmp_path):
    d = make(tmp_path)
    r = run(d, "meeting with sam@x.com today at 10am for 1 hour")
    assert "already passed" in r[-1].text
    r = run(d, "5 pm")
    assert r[-1].action == "ready"
    d.confirm_prompt("summary")
    r = run(d, "make it 6 pm instead")              # edit at confirmation keeps the 1-hour length
    assert r[-1].action == "ready" and d.meeting.start_time == "18:00" and d.meeting.minutes() == 60
    d.confirm_prompt("summary")
    assert run(d, "yes")[-1].action == "book"


def test_conflict_pick_and_keep(tmp_path):
    d = make(tmp_path)
    run(d, "meeting with a@b.com tomorrow 3pm to 4pm")
    m = d.meeting
    busy = [Busy(datetime(2026, 12, 3, 14, 30, tzinfo=IST), datetime(2026, 12, 3, 15, 30, tzinfo=IST), "Lab")]
    sugg = suggest_slots(busy, m.start_dt(), m.end_dt(), NOW)
    assert sugg and all(not (s < busy[0].end and s.replace(hour=s.hour + 1) > busy[0].start) for s in sugg)
    r = d.conflict_prompt(busy, sugg)
    assert "clashes" in r.text and "1)" in r.text
    r = run(d, "2")
    assert r[-1].action == "ready" and d.meeting.start_time == sugg[1].strftime("%H:%M")
    assert d.meeting.minutes() == 60
    d.conflict_prompt(busy, sugg)
    assert run(d, "keep it")[-1].action == "ready" and d.conflicts_ok


def test_cancel(tmp_path):
    d = make(tmp_path)
    run(d, "meeting with John tomorrow")
    r = run(d, "cancel")
    assert r[-1].action == "cancelled" and not d.meeting.attendees


class FakeLLM(LLMClient):
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, user):
        return self.reply


def test_llm_cannot_invent_emails(tmp_path):
    reply = ('{"title": "Budget review", "date": "2026-12-03", "start_time": "15:00", "end_time": null,'
             ' "duration_minutes": 30, "time_hint": null, "attendees": [{"name": "John", "emails": ["john@company.com"]}],'
             ' "description": null, "timezone": "Asia/Kolkata", "add_meet": true, "send_invites": true}')
    logs = []
    d = Dialogue(LLMNLU(FakeLLM(reply), log=logs.append), Contacts(tmp_path / "c.json"), now_fn=lambda: NOW)
    r = d.handle("Budget review with John tomorrow 3pm for 30 min")
    assert d.meeting.attendees[0].emails == []                 # invented address dropped
    assert "John's email" in r.text and any("john@company.com" in s for s in logs)


def test_llm_bad_output_falls_back(tmp_path):
    d = Dialogue(LLMNLU(FakeLLM("sorry, I can't"), log=lambda s: None), Contacts(tmp_path / "c.json"),
                 now_fn=lambda: NOW)
    d.handle("meeting with jo@x.com tomorrow at 3 pm for 1 hour")
    assert d.meeting.start_time == "15:00" and d.meeting.invite_emails() == ["jo@x.com"]


def test_llm_prompt_has_calendar():
    nlu = LLMNLU(FakeLLM("{}"))
    from meet_agent.rules import Ctx
    p = nlu.build_prompt(Meeting(), "hi", Ctx(now=NOW))
    assert "Thu 2026-12-03 (tomorrow)" in p and "Mon 2026-12-07" in p


def test_parse_chip_real_format():
    t = ("8:10pm to 9:15pm, Flight to Coimbatore (6E 734), Nithin 06, Accepted, Location: Chennai MAA, "
         "4 December 2026Flight to Coimbatore (6E 734)8:10 – 9:15pmChennai MAA")
    b = parse_chip(t, date(2026, 12, 4), IST)
    assert (b.start.hour, b.start.minute, b.end.hour, b.end.minute) == (20, 10, 21, 15)
    assert b.title == "Flight to Coimbatore (6E 734)"
    b = parse_chip("11 to 1pm, Lunch, x", date(2026, 12, 4), IST)
    assert (b.start.hour, b.end.hour) == (11, 13)
    b = parse_chip("14:00 to 15:30, Sync, x", date(2026, 12, 4), IST)
    assert (b.start.hour, b.end.hour, b.end.minute) == (14, 15, 30)
    assert parse_chip("All day, Holiday, x", date(2026, 12, 4), IST) is None
    assert parse_chip("3pm to 4pm, Old, Declined, x", date(2026, 12, 4), IST) is None


if __name__ == "__main__":
    import tempfile
    import inspect
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                if inspect.signature(fn).parameters:
                    with tempfile.TemporaryDirectory() as t:
                        fn(Path(t))
                else:
                    fn()
                print("ok  ", name)
            except Exception as e:
                fails += 1
                print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
