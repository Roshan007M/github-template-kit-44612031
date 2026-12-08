# Test Log - AI-59 Project Timesheet Status Reporter

## Test environment

| Item | Value |
|---|---|
| Date of run | 08 Dec 2026 |
| Where the tests ran | Linux build environment (not Windows) |
| Python | 3.11.18 |
| Packages | streamlit 1.68.0, pandas 2.3.3, plotly 7.2.0, groq 1.7.0, python-dotenv 1.2.4, pytest 9.2.0 (installed from `requirements.txt` into a fresh virtual environment) |
| Command | `python -m pytest -v` |
| Result | **33 passed, 0 failed** (2.6 s) |
| Groq API | Not called by the automated tests (`TIMESHEET_DISABLE_AI=1` is set, so a key in `.env` is ignored). AI behaviour is tested with a fake client that returns chosen text or raises real Groq SDK exceptions. |

The full suite was also run with Python 3.13 and pandas 3.0.5: 33 passed.

These results are from a Linux machine. The app has since been opened on Windows (Dashboard figures matched these results: 7 projects, 1,550.5 hours, 7 flagged entries), but the test suite has **not yet been run on Windows**. To confirm, run `python -m pytest -v` in PowerShell or Command Prompt and add the result here.

## Required test cases

| # | Test case | Input | Expected result | Actual result | Pass/Fail |
|---|---|---|---|---|---|
| 1 | Valid CSV with 200+ records | `data/timesheets.csv` (240 rows) | File accepted, all 7 columns found, no invalid rows | Accepted: 240 rows read, 240 used, 0 invalid, 7 suspicious (flagged, kept) | PASS |
| 2 | Empty CSV | 0-byte file; header-only file | Clear error, no crash | "The uploaded file is empty (0 bytes)..." and "The file has a header row but no timesheet entries..." | PASS |
| 3 | Missing required column | CSV without `budget_hours` | Clear error naming the column | "Missing required column(s): budget_hours. Required columns are: ..." | PASS |
| 4 | Duplicate entry IDs | 2 exact copies + 1 reused ID with different content | Flagged, nothing silently removed, no double counting | Exact copies marked INVALID (excluded, listed); reused ID kept and marked SUSPICIOUS; all 4 rows still in the data; total 15.0 h (5+6+4) | PASS |
| 5 | Invalid date | `2026-02-30`, `not-a-date` | Flagged as invalid, excluded from totals, original text kept | Both flagged "Invalid date" and excluded; original value `2026-02-30` unchanged in the data | PASS |
| 6 | Negative hours | `-3` and `eight` | Flagged as invalid, excluded | "Negative hours" and "Invalid hours" flagged; project total = 5.0 h (only the valid row) | PASS |
| 7 | Zero budget hours | Project with `budget_hours = 0` | No division by zero; BUDGET REVIEW instead of a colour | Budget used % = NaN (shown as "—"), remaining = NaN, status BUDGET REVIEW, note "Budget review required" | PASS |
| 8 | A 24-hour entry | TS-0115 in the sample (24.0 h) | Flagged for review, kept in totals, value not changed | Flagged "24-hour entry" (SUSPICIOUS), included; text still `24.0`; Helix total 163.0 h includes it | PASS |
| 9 | Utilisation below 80% | 79.99%; 150 of 200 h | GREEN | 79.99% -> GREEN; 75.00% -> GREEN | PASS |
| 10 | Utilisation 80% to 100% | exactly 80%, exactly 100%, 90%, 208 of 260 h | AMBER | All AMBER (including the 208/260 floating-point edge) | PASS |
| 11 | Utilisation above 100% | 100.01%; 230 of 200 h | RED | 100.01% -> RED; 115.00% -> RED, remaining -30.0 h | PASS |
| 12 | Groq API failure | Simulated connection error, timeout, invalid key (401), rate limit (429), server error (500); no API key | Python fallback with a clear reason, no crash | Every case returned the Python explanation with a reason, e.g. "Groq rejected the API key (invalid or expired)..." | PASS |
| 13 | AI returns an incorrect RAG status | Fake AI says `STATUS: GREEN` for a RED project; another says "really amber" | AI text rejected, Python fallback shown | Rejected: "The AI declared status 'GREEN', but the Python-calculated status is RED..."; fallback text states RED; rejected text kept for transparency | PASS |

## Additional automated tests

| # | Test case | Expected result | Actual result | Pass/Fail |
|---|---|---|---|---|
| 14 | AI explanation with the correct status and figures | Accepted and shown | Accepted (source = ai) | PASS |
| 15 | AI invents a percentage (95% instead of 90.19%) | Rejected | Rejected: "The AI stated percentage(s) 95% that were not calculated by Python" | PASS |
| 16 | Empty, `None` and malformed AI responses | Fallback, no crash | Fallback each time; malformed -> "The Groq response was malformed" | PASS |
| 17 | Zero-budget project and the RAG explanation | AI not called; Python budget-review message | 0 API calls; Python message shown | PASS |
| 18 | Minimum data sent to Groq | No employee IDs, no raw CSV rows, small prompts | No `EMP-` IDs, no raw entry rows, each prompt under 8,000 characters, at most 8 tasks | PASS |
| 19 | Budget figures vs an independent calculation | Same totals, %, remaining, >12 h counts | All 7 projects match; KPI total 1,550.5 h, 2 over budget, 7 suspicious | PASS |
| 20 | Weekly effort adds up to project totals | Equal; weeks start on Monday | Equal for every project | PASS |
| 21 | Email with a wrong status | Rejected; Python template email used, all projects present | Rejected ("Apollo CRM Revamp ... found RED, expected GREEN"); template used | PASS |
| 22 | Missing task description / employee | Warning only, row still counted | 2 of 2 rows used; task shown as "(no description)" | PASS |
| 23 | Streamlit app: every page | No exceptions or errors on the sample data; email generates | All 7 pages rendered; email starts with "Subject:" | PASS |
| 24 | Streamlit app: bad files | Clear error, no crash | Errors shown on Dashboard, Upload and Data Quality pages | PASS |
| 25 | In-app self-checks | All pass | 10 of 10 PASS | PASS |

## Search bar tests (added with the search feature)

| # | Test case | Expected result | Actual result | Pass/Fail |
|---|---|---|---|---|
| 26 | Exact keyword search `EMP-004 2026-11-24`; quoted phrase; no match | 2 records; phrase matched; empty result | TS-0147 and TS-0152; 6 phrase matches; empty | PASS |
| 27 | Rule-based: "Entries over 12 hours", "Suspicious entries for Helix", "Phoenix work in the last week of data" | Correct filters and records | >12 h filter -> 5 records; Helix + SUSPICIOUS -> TS-0115, TS-0123; Phoenix from 2026-11-30 | PASS |
| 28 | AI search with a fake Groq JSON filter, question containing EMP-008 | Filter validated, unknown project dropped, ID applied by Python and not sent | 1 record (TS-0173); warning for "Unknown Project"; no `EMP-` or row data in the prompt; counts from Pandas | PASS |
| 29 | AI search when Groq fails, returns non-JSON, or no key | Falls back to rule-based search with a reason | Rule-based results (5 records) with "AI search failed..." / "did not return a usable filter" / "No Groq API key" | PASS |
| 30 | "Who worked the most hours?" and similar | Refused, AI not called | Refused 3 of 3; 0 API calls; "top tasks for Phoenix" is not refused | PASS |
| 31 | AI filter with swapped dates, 30 hours, "eight", unknown status | Bad values dropped with warnings, dates swapped | 4 warnings; dates swapped; only INVALID status kept; broken JSON returns None | PASS |
| 32 | AI marks the question as not a record search | Refusal message shown | "The AI could not turn this into a record search..." | PASS |
| 33 | Search page in Streamlit | No exceptions; keyword search and example buttons work | 240 records before search; 2 after keyword search; example -> 5 records (rule-based, no key) | PASS |

Browser check (headless Chrome): "Suspicious entries for Helix" -> 2 records with the filters table; "who worked the most hours" -> refusal message; "testing tasks in November under 6 hours" -> 6 records. PASS.

## Manual checks (run in the build environment)

| Check | Result |
|---|---|
| Real file uploads in a browser (headless Chrome) using `data/test_cases/` | `04_duplicate_ids.csv` accepted (33 rows, 31 used); `01_empty.csv` and `03_missing_budget_column.csv` showed clear errors; `06_invalid_hours.csv` accepted (30 rows, 27 used). PASS |
| Every page opened with every file in `data/test_cases/` | No exceptions on any page. PASS |
| Real Groq SDK call when the network is unavailable | The build environment cannot reach api.groq.com. The real SDK raised a connection error and the app showed "Could not connect to the Groq API (network error)..." with the Python fallback. PASS |
| Live Groq call with a valid key (AI reports, email, AI search) | **Not performed** - no API key was available in the build environment. |
| Streamlit Community Cloud deployment | **Not performed** - see README for the steps. |

## Prompt improvement and re-test

**The change (one prompt):** `prompts/rag_explanation.txt`

- v1 (original, kept in `prompts/archive/rag_explanation_v1.txt`): one short instruction - "Explain why the project received this status."
- v2 (improved): states the fixed thresholds, says the status is final, forbids recalculating or naming any other status, limits length, and requires the strict format `STATUS: <status>` / `EXPLANATION: <2-3 sentences>`.

**Why:** the Python guard rejects any AI text that mentions a different status or a number Python did not calculate. A free-form answer to v1 is likely to describe the whole Red/Amber/Green scale or compute new figures, which the guard would reject, so the user would see the fallback instead of the AI text.

**Re-test status: NOT YET RUN against Groq.** No Groq API key was available in the build environment, so I could not measure whether v2 actually performs better. I am not claiming an improvement.

What has been checked:
- Both prompt versions load and every placeholder is filled (checked in the build environment).
- The re-test script `tests/prompt_retest.py` was dry-run with a fake client to confirm it runs and writes its report. Those fake results are not model output and are not reported here.

To complete this section, run with a valid key:

```powershell
python tests\prompt_retest.py --runs 3
```

The script sends both versions to Groq for the 6 budgeted projects, runs every answer through the same guard the app uses, and writes `tests/prompt_retest_results.md` (acceptance rate, rejection reasons, an example answer from each version). Copy the summary table here and state honestly whether v2 helped, made no difference, or made things worse.
