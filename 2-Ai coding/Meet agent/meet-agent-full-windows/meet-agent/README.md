# AI Google Meet Scheduler

Type or say one sentence and get a booked Google Calendar event with a working Google Meet link.

```
You: Schedule a meeting with John tomorrow at 3 PM about the project
Assistant: How long should the meeting be? I'd suggest 30 minutes. Is that okay?
You: yes
Assistant: What is John's email address so I can invite them?
You: john at gmail dot com
  … Checking your calendar for Thursday, 3 December 2026...
  … Filling in the new event in Google Calendar...
Assistant: Meeting:   Project discussion
           Date:      Thursday, 3 December 2026
           Time:      3:00 PM – 3:30 PM  (30 min)
           Timezone:  Asia/Kolkata
           Attendees: John <john@gmail.com>
           Platform:  Google Meet
           Calendar:  you@gmail.com
           (Checked in Google Calendar's form: 3 Dec 2026, 3:00pm – 3:30pm ✓)
           Should I create this meeting and send the invitations?
You: yes
Assistant: ✅ Your Google meeting has been successfully scheduled!
           - Google Meet link: https://meet.google.com/abc-defg-hij  ← copied to your clipboard
```

**No Google Calendar API, no MCP servers, no connectors, no CSV/JSON uploads.** The agent controls
the Google Calendar **website** in a real Chrome window (Playwright), using the Google account
you sign in to there.

---

## Setup (Windows, about 3 minutes)

Requires **Python 3.10+** (tick "Add Python to PATH" when installing) and **Google Chrome**.
Open the `meet-agent` folder in VS Code, open a terminal (**Ctrl + `**, PowerShell), then:

```powershell
cd meet-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # then paste a free Gemini key into .env (see below)
python agent.py
```

If PowerShell refuses to run the activate script, run this once and try again:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

* **Google Chrome** must be installed. If you don't have it, run `playwright install chromium` once.
* **AI key (recommended):** get a free key at <https://aistudio.google.com/apikey> and set
  `GEMINI_API_KEY=` in `.env`. Claude, OpenAI or a local Ollama model also work (see `.env.example`).
  With no key, the agent still works using its built-in rule-based parser. It's less flexible
  but handles all the examples in this README.
* **First run:** a Chrome window opens. Sign in to Google there once. The agent keeps its own
  Chrome profile (`C:\Users\<you>\.meet-agent\chrome-profile`), so you stay signed in next time.

## Using it

```bash
python agent.py                                              # chat
python agent.py "Book a 30-minute meeting with Dr. Meera Iyer"  # start with a command
python agent.py --voice                                      # press Enter, speak; it talks back
python agent.py --account you@gmail.com                      # refuse to book from any other account
```

Things it understands:

| You say | It does |
|---|---|
| "Schedule a meeting with John tomorrow at 3 PM." | asks for the length (suggests 30 min) and John's email |
| "Create a Google Meet with the project team on Friday." | asks for the time, then the team's emails (comma-separated) |
| "Book a 30-minute meeting with Dr. Meera Iyer." | asks for date & time, then her email |
| "Schedule a meeting next Monday at 10 AM for one hour." | asks who to invite (or "no one") |
| "Create a meeting with Alex and send the invitation." | asks when, how long, and Alex's email |
| "Book a call tomorrow evening." | "What time tomorrow evening?" |
| "Create a Google Meet for the robotics team at 11." | 11 AM, asks the date and emails |
| "…at 4 PM PST", "…from 3 to 4:30", "…on 12 Dec", "…agenda: review the PCB" | timezones, ranges, dates, description |

During the chat you can say **"make it 4 PM instead"**, **"add priya@x.com"**, **"no Meet link"**,
**"skip"** (for an email you don't have), **"cancel"**, or **"quit"**.

**Emails are never invented.** The AI's output is checked, and any address you didn't type or spell
out is discarded. Emails you give are saved to `contacts.json`, so "meet John" works next time without
asking. You can also edit that file yourself, e.g. `{"john": "john@x.com", "robotics team": ["a@x.com", "b@y.com"]}`.

## How it works (maps to the spec)

```
your words ──► AI extraction (Gemini/Claude/OpenAI/Ollama, or rules) ──► validated meeting draft
                                                                            │ missing info? ask one thing
                                                                            ▼
Chrome ► calendar.google.com ► verify signed-in account ► open the day ► read your events
       ► clash? tell you + suggest free slots (never moves the time on its own)
       ► open Calendar's own "new event" page with the details ► verify title / guests / times
       ► switch on Google Meet ► show you the summary ► you say yes
       ► click Save ► answer "Send invitations?" ► find the saved event on the calendar
       ► open it and read the real Meet link ► report (and copy the link)
```

| File | Role |
|---|---|
| `agent.py` | terminal/voice interface, ties everything together |
| `meet_agent/llm.py` | LLM providers, the extraction prompt, strict validation of the AI's JSON |
| `meet_agent/rules.py` | offline parser for dates, times, durations, names, emails, timezones |
| `meet_agent/dialogue.py` | what's missing, follow-up questions, conflicts, confirmation |
| `meet_agent/calendar_bot.py` | Playwright automation of the Google Calendar website |
| `meet_agent/voice.py` | microphone input (silence detection) and spoken replies |
| `meet_agent/contacts.py` | local name → email address book |

The new-event page is opened through Calendar's own "create event" link
(`calendar.google.com/calendar/render?action=TEMPLATE…`) instead of clicking through date pickers.
It's the same Calendar web page you'd get by clicking **Create**, but far more reliable to fill.
The agent then reads the form back to check it, adds any missing guests by typing them in, adds
Google Meet with the Meet button, and clicks **Save**.

## Voice mode

`python agent.py --voice`: press **Enter**, talk, and pause when you're done. You can still type
instead. Emails can be spoken ("meera dot iyer at gmail dot com"). Replies are spoken with Windows text-to-speech
(install it once with `pip install pyttsx3`). Make sure microphone access is allowed for desktop apps in
**Windows Settings → Privacy & security → Microphone**.
Transcription uses Google's free speech recogniser by default. For offline transcription:
`pip install faster-whisper` and set `STT_ENGINE=whisper` in `.env`. Add `--mute` to type-and-listen
without spoken replies.

## Troubleshooting

* **Google says "This browser or app may not be secure" when signing in.** Close all Chrome windows and run
  `.\start_chrome.ps1` in PowerShell. It opens a normal Chrome window on the agent's profile. Sign in there,
  then run `python agent.py --cdp http://localhost:9222`. You can also put
  `CHROME_CDP_URL=http://localhost:9222` in `.env`.
* **"profile is already open".** Close the agent's other Chrome window (or the other running agent).
* **Times look shifted.** Your Google Calendar's display timezone (Calendar settings → Time zone)
  should match `CALENDAR_TZ` (defaults to Asia/Kolkata). The summary warns you if the form disagrees.
* **A step fails.** The agent saves a screenshot in `debug/` and says so. It never reports a
  meeting as booked unless Calendar confirmed the save.
* Google Calendar's interface must be in **English**, since the agent finds buttons by their labels.
* `--debug` prints what the AI extracted on each turn.

## Tests

```powershell
python tests\test_agent.py      # or: python -m pytest -q
```

Offline tests cover the spec's example conversations, spoken emails, conflicts and alternative slots,
edits at confirmation, cancelling, the "never invent emails" guard, and parsing of real
Calendar event chips.
