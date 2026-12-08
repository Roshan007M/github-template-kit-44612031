"""
Automated tests for the AI-59 Project Timesheet Status Reporter.

Run from the project root (Windows PowerShell or Command Prompt):
    python -m pytest -v

The Groq API is never called by these tests (TIMESHEET_DISABLE_AI=1 is set
below, so a key in .env is ignored). AI behaviour is tested with a fake client
that returns chosen text or raises real Groq SDK exceptions, so the tests are
repeatable and need no API key or network.
"""

from __future__ import annotations

import io
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import groq
import httpx
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Never call the real Groq API from the tests, even if a key is configured on this machine.
os.environ["TIMESHEET_DISABLE_AI"] = "1"

from utils import data_processor as dp  # noqa: E402
from utils import rag_engine  # noqa: E402
from utils.ai_service import AIService  # noqa: E402
from utils.validation import INVALID, REQUIRED_COLUMNS, SUSPICIOUS, validate_timesheet  # noqa: E402

SAMPLE = ROOT / "data" / "timesheets.csv"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_csv(rows: list[list], columns: list[str] | None = None) -> bytes:
    df = pd.DataFrame(rows, columns=columns or REQUIRED_COLUMNS)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def project_rows(project: str, total_hours: float, budget: float, prefix: str = "X") -> list[list]:
    """Split total_hours into realistic 8-hour (or smaller) entries on separate days."""
    rows, remaining, day, i = [], float(total_hours), 2, 1
    while remaining > 1e-9:
        h = min(8.0, remaining)
        rows.append([f"{prefix}-{i:03d}", f"EMP-{100 + i % 5:03d}", project, "Build work",
                     f"2026-11-{day:02d}", h, budget])
        remaining = round(remaining - h, 4)
        day = day + 1 if day < 28 else 2
        i += 1
    return rows


def metrics_for(raw: bytes) -> pd.DataFrame:
    report = validate_timesheet(raw)
    assert report.ok, report.errors
    return dp.compute_project_metrics(report.data, report.project_budgets)


class FakeGroqClient:
    """Mimics groq.Groq().chat.completions.create(). `reply` is text, an exception, or a callable."""

    def __init__(self, reply):
        self.reply = reply
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        value = self.reply(kwargs) if callable(self.reply) else self.reply
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=value))])


def fake_service(reply) -> AIService:
    return AIService(client=FakeGroqClient(reply), model="openai/gpt-oss-120b", read_settings=False)


@pytest.fixture(scope="module")
def sample_report():
    return validate_timesheet(SAMPLE.read_bytes())


@pytest.fixture(scope="module")
def sample_metrics(sample_report):
    return dp.compute_project_metrics(sample_report.data, sample_report.project_budgets)


# --------------------------------------------------------------------------- #
# TC01-TC08: CSV validation and edge cases
# --------------------------------------------------------------------------- #
def test_tc01_valid_csv_with_200_plus_records(sample_report):
    assert sample_report.ok
    assert sample_report.total_rows >= 200
    assert list(sample_report.data[REQUIRED_COLUMNS].columns) == REQUIRED_COLUMNS
    assert sample_report.invalid_rows == 0
    assert sample_report.included_rows == sample_report.total_rows


def test_tc02_empty_csv_is_rejected_with_clear_message():
    report = validate_timesheet(b"")
    assert not report.ok
    assert "empty" in report.errors[0].lower()
    headers_only = validate_timesheet(",".join(REQUIRED_COLUMNS).encode("utf-8") + b"\n")
    assert not headers_only.ok
    assert "no timesheet entries" in headers_only.errors[0].lower()


def test_tc03_missing_required_column_is_rejected():
    raw = make_csv([["T-1", "EMP-001", "P", "Work", "2026-11-02", 5, 100]],
                   columns=REQUIRED_COLUMNS)
    df = pd.read_csv(io.BytesIO(raw)).drop(columns=["budget_hours"])
    report = validate_timesheet(df.to_csv(index=False).encode("utf-8"))
    assert not report.ok
    assert "budget_hours" in report.errors[0]
    assert "Missing required column" in report.errors[0]


def test_tc04_duplicate_entry_ids_are_flagged_not_silently_removed():
    rows = [
        ["T-1", "EMP-001", "P", "Work", "2026-11-02", 5, 100],
        ["T-2", "EMP-002", "P", "Work", "2026-11-02", 6, 100],
        ["T-1", "EMP-001", "P", "Work", "2026-11-02", 5, 100],  # exact copy
        ["T-2", "EMP-003", "P", "Other work", "2026-11-03", 4, 100],  # same ID, different entry
    ]
    report = validate_timesheet(make_csv(rows))
    assert report.ok
    assert report.total_rows == 4  # every row is still present
    data = report.data
    assert data.loc[2, "review_status"] == INVALID and not data.loc[2, "include_in_calculations"]
    assert data.loc[0, "review_status"] == SUSPICIOUS
    assert (data.loc[[1, 3], "review_status"] == SUSPICIOUS).all()
    assert set(report.issues["issue"]) >= {"Duplicate entry", "Duplicate entry ID"}
    metrics = dp.compute_project_metrics(data, report.project_budgets)
    assert metrics.loc[0, "total_hours"] == 15.0  # 5 + 6 + 4, exact copy not double counted


def test_tc05_invalid_date_is_flagged_and_excluded():
    rows = [
        ["T-1", "EMP-001", "P", "Work", "2026-11-02", 5, 100],
        ["T-2", "EMP-001", "P", "Work", "2026-02-30", 5, 100],
        ["T-3", "EMP-001", "P", "Work", "not-a-date", 5, 100],
    ]
    report = validate_timesheet(make_csv(rows))
    assert report.ok
    bad = report.issues[report.issues["issue"] == "Invalid date"]
    assert sorted(bad["entry_id"]) == ["T-2", "T-3"]
    assert report.invalid_rows == 2
    assert report.data.loc[1, "date"] == "2026-02-30"  # original value kept


def test_tc06_negative_hours_are_flagged_and_excluded():
    rows = [
        ["T-1", "EMP-001", "P", "Work", "2026-11-02", 5, 100],
        ["T-2", "EMP-002", "P", "Work", "2026-11-02", -3, 100],
        ["T-3", "EMP-003", "P", "Work", "2026-11-02", "eight", 100],
    ]
    report = validate_timesheet(make_csv(rows))
    issues = report.issues.set_index("entry_id")["issue"]
    assert issues["T-2"] == "Negative hours"
    assert issues["T-3"] == "Invalid hours"
    metrics = dp.compute_project_metrics(report.data, report.project_budgets)
    assert metrics.loc[0, "total_hours"] == 5.0


def test_tc07_zero_budget_never_divides_and_needs_budget_review():
    raw = make_csv(project_rows("Zero Budget Project", 40, 0))
    metrics = metrics_for(raw)
    row = metrics.iloc[0]
    assert row["rag_status"] == rag_engine.BUDGET_REVIEW
    assert math.isnan(row["budget_used_pct"])
    assert math.isnan(row["remaining_hours"])
    assert "budget review" in row["budget_note"].lower()
    assert math.isnan(rag_engine.budget_used_pct(40, 0))  # no ZeroDivisionError


def test_tc08_24_hour_entry_is_flagged_kept_and_unchanged(sample_report, sample_metrics):
    data = sample_report.data
    row = data[data["hours_value"] == 24].iloc[0]
    assert row["hours"] == "24.0"  # original text untouched
    assert row["review_status"] == SUSPICIOUS
    assert bool(row["include_in_calculations"])
    issues = sample_report.issues
    assert "24-hour entry" in set(issues.loc[issues["entry_id"] == row["entry_id"], "issue"])
    helix = sample_metrics.set_index("project").loc["Helix Security Audit"]
    assert helix["total_hours"] == 163.0  # the 24 hours are included in the total


# --------------------------------------------------------------------------- #
# TC09-TC11: Rule-based RAG status
# --------------------------------------------------------------------------- #
def test_tc09_utilization_below_80_is_green():
    assert rag_engine.determine_rag(79.99, 100) == rag_engine.GREEN
    metrics = metrics_for(make_csv(project_rows("Green Project", 150, 200)))
    assert metrics.loc[0, "budget_used_pct"] == 75.0
    assert metrics.loc[0, "rag_status"] == rag_engine.GREEN


def test_tc10_utilization_80_to_100_is_amber():
    assert rag_engine.determine_rag(80.0, 100) == rag_engine.AMBER
    assert rag_engine.determine_rag(100.0, 100) == rag_engine.AMBER
    raw = make_csv(project_rows("Exactly 80", 80, 100, "A") + project_rows("Exactly 100", 100, 100, "B")
                   + project_rows("Ninety", 180, 200, "C"))
    statuses = metrics_for(raw).set_index("project")["rag_status"]
    assert statuses.to_dict() == {"Exactly 80": "AMBER", "Exactly 100": "AMBER", "Ninety": "AMBER"}
    assert rag_engine.determine_rag(rag_engine.budget_used_pct(208, 260), 260) == rag_engine.AMBER


def test_tc11_utilization_above_100_is_red():
    assert rag_engine.determine_rag(100.01, 100) == rag_engine.RED
    metrics = metrics_for(make_csv(project_rows("Red Project", 230, 200)))
    assert metrics.loc[0, "budget_used_pct"] == 115.0
    assert metrics.loc[0, "remaining_hours"] == -30.0
    assert metrics.loc[0, "rag_status"] == rag_engine.RED


# --------------------------------------------------------------------------- #
# TC12-TC13: Groq failures and wrong AI status
# --------------------------------------------------------------------------- #
def test_tc12_groq_api_failure_falls_back_without_crashing(sample_metrics):
    request = httpx.Request("POST", GROQ_URL)
    failures = {
        "connection": groq.APIConnectionError(request=request),
        "timeout": groq.APITimeoutError(request=request),
        "invalid key": groq.AuthenticationError("Invalid API Key",
                                                response=httpx.Response(401, request=request), body=None),
        "rate limit": groq.RateLimitError("Rate limit", response=httpx.Response(429, request=request), body=None),
        "server": groq.InternalServerError("Server error", response=httpx.Response(500, request=request),
                                           body=None),
    }
    row = sample_metrics.iloc[0]
    for name, exc in failures.items():
        result = fake_service(exc).rag_explanation_for_row(row)
        assert result.source == "fallback", name
        assert row["rag_status"] in result.text, name
        assert result.message, name
    assert "API key" in fake_service(failures["invalid key"]).rag_explanation_for_row(row).message
    no_key = AIService(api_key="", read_settings=False)
    assert not no_key.available
    result = no_key.rag_explanation_for_row(row)
    assert result.source == "fallback" and "No Groq API key" in result.message


def test_tc13_ai_returning_incorrect_rag_status_is_rejected(sample_metrics):
    red_row = sample_metrics[sample_metrics["rag_status"] == rag_engine.RED].iloc[0]
    wrong = fake_service("STATUS: GREEN\nEXPLANATION: The project is comfortably within its budget.")
    result = wrong.rag_explanation_for_row(red_row)
    assert result.source == "fallback"
    assert "GREEN" in result.message and "RED" in result.message
    assert "status is RED" in result.text
    assert result.raw_ai_text.startswith("STATUS: GREEN")
    sneaky = fake_service("STATUS: RED\nEXPLANATION: Usage is high, but the project is really amber.")
    assert sneaky.rag_explanation_for_row(red_row).source == "fallback"


# --------------------------------------------------------------------------- #
# Additional checks
# --------------------------------------------------------------------------- #
def test_tc14_correct_ai_explanation_is_accepted(sample_metrics):
    row = sample_metrics[sample_metrics["project"] == "Phoenix Mobile App"].iloc[0]
    text = ("STATUS: RED\nEXPLANATION: Phoenix Mobile App has used 122.05% of its budget, which is above the "
            "100% limit. It is 48.5 hours over budget, so scope or budget needs to be agreed.")
    result = fake_service(text).rag_explanation_for_row(row)
    assert result.source == "ai"
    assert result.text.startswith("Phoenix Mobile App has used 122.05%")


def test_tc15_ai_inventing_numbers_is_rejected(sample_metrics):
    row = sample_metrics[sample_metrics["project"] == "Orion Data Migration"].iloc[0]
    result = fake_service("STATUS: AMBER\nEXPLANATION: The project has used 95% of its budget.") \
        .rag_explanation_for_row(row)
    assert result.source == "fallback" and "95%" in result.message


def test_tc16_empty_and_malformed_ai_responses(sample_metrics):
    row = sample_metrics.iloc[0]
    assert fake_service("").rag_explanation_for_row(row).source == "fallback"
    assert fake_service(None).rag_explanation_for_row(row).source == "fallback"
    broken = AIService(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[])))), read_settings=False)
    result = broken.rag_explanation_for_row(row)
    assert result.source == "fallback" and "malformed" in result.message


def test_tc17_zero_budget_project_is_not_sent_for_rag_explanation(sample_metrics):
    row = sample_metrics[sample_metrics["rag_status"] == rag_engine.BUDGET_REVIEW].iloc[0]
    client = FakeGroqClient("STATUS: GREEN\nEXPLANATION: fine")
    service = AIService(client=client, read_settings=False)
    result = service.rag_explanation_for_row(row)
    assert result.source == "python"
    assert client.calls == []
    assert "budget review" in result.text.lower()


def test_tc18_prompts_contain_minimum_data_and_no_employee_ids(sample_report, sample_metrics):
    client = FakeGroqClient("Work focused on firewall reviews and penetration testing for the audit.")
    service = AIService(client=client, read_settings=False)
    project = "Helix Security Audit"
    row = sample_metrics.set_index("project").loc[project]
    tasks = dp.tasks_for_prompt(sample_report.data, project)
    service.project_summary(project, tasks, float(row["total_hours"]), int(row["entries"]), "Nov 2026",
                            row["rag_status"])
    weeks = dp.available_weeks(sample_report.data)
    facts = dp.build_report_facts(sample_report.data, sample_report.project_budgets, sample_report.issues, weeks[-1])
    service.weekly_email(facts)
    assert len(client.calls) == 2
    for call in client.calls:
        text = " ".join(m["content"] for m in call["messages"])
        assert "EMP-" not in text
        assert "TS-0001" not in text  # the raw CSV is never pasted
        assert len(text) < 8000
    assert len(tasks) <= dp.TOP_TASKS_FOR_AI


def test_tc19_budget_calculations_match_independent_formula(sample_report, sample_metrics):
    raw = pd.read_csv(SAMPLE)
    expected = raw.groupby("project").agg(total=("hours", "sum"), budget=("budget_hours", "first"),
                                          entries=("entry_id", "count"), over12=("hours", lambda s: (s > 12).sum()))
    m = sample_metrics.set_index("project")
    for project, exp in expected.iterrows():
        assert m.loc[project, "total_hours"] == pytest.approx(exp["total"])
        assert m.loc[project, "entries"] == exp["entries"]
        assert m.loc[project, "entries_over_12h"] == exp["over12"]
        if exp["budget"] > 0:
            assert m.loc[project, "budget_used_pct"] == pytest.approx(round(exp["total"] / exp["budget"] * 100, 2))
            assert m.loc[project, "remaining_hours"] == pytest.approx(exp["budget"] - exp["total"])
    kpis = dp.compute_kpis(sample_metrics, sample_report.data)
    assert kpis["total_hours"] == pytest.approx(raw["hours"].sum())
    assert kpis["projects_over_budget"] == 2
    assert kpis["suspicious_entries"] == 7


def test_tc20_weekly_effort_adds_up_to_project_totals(sample_report, sample_metrics):
    weekly = dp.weekly_effort(sample_report.data)
    by_project = weekly.groupby("project")["hours"].sum()
    totals = sample_metrics.set_index("project")["total_hours"]
    for project in totals.index:
        assert by_project[project] == pytest.approx(totals[project])
    assert (weekly["week_start"].dt.weekday == 0).all()


def test_tc21_email_with_wrong_status_is_rejected_and_template_used(sample_report):
    weeks = dp.available_weeks(sample_report.data)
    facts = dp.build_report_facts(sample_report.data, sample_report.project_budgets, sample_report.issues, weeks[-1])
    good_template = dp.render_template_email(facts)
    statuses = {p["project"]: p["status"] for p in facts["projects"]}
    ok, problems = rag_engine.validate_email(good_template, statuses, facts["overall_status"],
                                             dp.allowed_email_percentages(facts))
    assert ok, problems
    tampered = good_template.replace("Apollo CRM Revamp - Status: GREEN", "Apollo CRM Revamp - Status: RED")
    result = fake_service(tampered).weekly_email(facts)
    assert result.source == "fallback"
    assert "Apollo CRM Revamp" in result.message
    assert result.text == good_template
    for project in statuses:
        assert project in result.text


def test_tc22_missing_task_description_is_a_warning_only():
    rows = [["T-1", "EMP-001", "P", "", "2026-11-02", 5, 100],
            ["T-2", "", "P", "Work", "2026-11-03", 3, 100]]
    report = validate_timesheet(make_csv(rows))
    assert report.included_rows == 2
    assert "Missing task description" in set(report.issues["issue"])
    assert (report.issues["severity"] == "WARNING").all()
    tasks = dp.task_breakdown(report.data)
    assert "(no description)" in set(tasks["task"])


def test_tc23_streamlit_app_runs_every_page_without_exceptions():
    from streamlit.testing.v1 import AppTest

    pages = ["Dashboard", "Timesheet Upload", "Search Records", "Project Analytics", "AI Project Reports",
             "Weekly Status Email", "Data Quality & Testing"]
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
        assert not at.error, page
    at.sidebar.radio[0].set_value("Weekly Status Email").run()
    generate = next(b for b in at.button if b.label == "Generate email")
    generate.click().run()
    assert not at.exception
    assert at.code and at.code[0].value.startswith("Subject:")


def test_tc24_streamlit_app_handles_bad_files_without_crashing():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    for raw in [b"", b"a,b,c\n1,2,3\n"]:
        at.session_state["raw_bytes"] = raw
        at.session_state["source_name"] = "bad.csv"
        at.session_state["is_sample"] = False
        for page in ["Dashboard", "Timesheet Upload", "Data Quality & Testing"]:
            at.sidebar.radio[0].set_value(page).run()
            assert not at.exception
            assert at.error  # a clear error message is shown


def test_tc25_in_app_self_checks_all_pass():
    checks = rag_engine.self_check_cases()
    assert len(checks) >= 10
    assert all(c["result"] == "PASS" for c in checks)


# --------------------------------------------------------------------------- #
# TC26-TC33: Record search (AI, rule-based and keyword)
# --------------------------------------------------------------------------- #
from utils import search_engine as se  # noqa: E402

SEARCH_JSON = (
    '```json\n{"projects": ["phoenix mobile app", "Unknown Project"], "task_keywords": [], '
    '"date_from": "2026-11-23", "date_to": "2026-11-30", "hours_greater_than": 12, "hours_at_least": null, '
    '"hours_less_than": null, "hours_at_most": null, "review_status": ["suspicious"], '
    '"unsupported_reason": null}\n```'
)


def test_tc26_keyword_search_finds_matching_records(sample_report):
    data = sample_report.data
    hits = se.keyword_search(data, "EMP-004 2026-11-24")
    assert sorted(hits["entry_id"]) == ["TS-0147", "TS-0152"]
    phrase = se.keyword_search(data, '"regression testing"')
    assert len(phrase) > 0 and phrase["task"].str.contains("regression testing", case=False).all()
    assert se.keyword_search(data, "zzz-no-such-text").empty


def test_tc27_rule_based_search_reads_simple_phrases(sample_report):
    data = sample_report.data
    over12 = se.run_search(data, "Entries over 12 hours", se.MODE_RULES)
    assert over12.mode_used == se.MODE_RULES and over12.filters.hours_greater_than == 12
    assert len(over12.results) == int((data["hours_value"] > 12).sum()) == 5
    helix = se.run_search(data, "Suspicious entries for Helix", se.MODE_RULES)
    assert helix.filters.projects == ["Helix Security Audit"] and helix.filters.review_status == ["SUSPICIOUS"]
    assert sorted(helix.results["entry_id"]) == ["TS-0115", "TS-0123"]
    week = se.run_search(data, "Phoenix work in the last week of data", se.MODE_RULES)
    assert str(week.filters.date_from) == "2026-11-30" and week.filters.projects == ["Phoenix Mobile App"]
    assert (week.results["project"] == "Phoenix Mobile App").all()


def test_tc28_ai_search_uses_validated_filters_and_masks_ids(sample_report):
    client = FakeGroqClient(SEARCH_JSON)
    service = AIService(client=client, read_settings=False)
    outcome = se.run_search(sample_report.data, "suspicious Phoenix entries over 12 hours by EMP-008",
                            se.MODE_AI, service)
    assert outcome.mode_used == se.MODE_AI
    assert outcome.filters.projects == ["Phoenix Mobile App"]
    assert outcome.filters.employees == ["EMP-008"]
    assert any("Unknown Project" in w for w in outcome.warnings)
    assert list(outcome.results["entry_id"]) == ["TS-0173"]
    sent = " ".join(m["content"] for m in client.calls[0]["messages"])
    assert "EMP-" not in sent and "TS-0" not in sent  # no IDs and no rows were sent
    stats = se.summarise_results(outcome.results, sample_report.data)
    assert stats == {"records": 1, "hours": 14.0, "hours_in_totals": 14.0, "projects": 1, "flagged": 1}


def test_tc29_ai_search_failure_falls_back_to_rule_based(sample_report):
    request = httpx.Request("POST", GROQ_URL)
    down = AIService(client=FakeGroqClient(groq.APIConnectionError(request=request)), read_settings=False)
    outcome = se.run_search(sample_report.data, "Entries over 12 hours", se.MODE_AI, down)
    assert outcome.mode_used == se.MODE_RULES and len(outcome.results) == 5
    assert "AI search failed" in outcome.message
    garbled = AIService(client=FakeGroqClient("Sorry, I cannot help with that."), read_settings=False)
    outcome = se.run_search(sample_report.data, "Entries over 12 hours", se.MODE_AI, garbled)
    assert outcome.mode_used == se.MODE_RULES and "usable filter" in outcome.message
    no_key = AIService(api_key="", read_settings=False)
    outcome = se.run_search(sample_report.data, "Entries over 12 hours", se.MODE_AI, no_key)
    assert outcome.mode_used == se.MODE_RULES and "No Groq API key" in outcome.message


def test_tc30_ranking_employees_is_refused_without_calling_ai(sample_report):
    client = FakeGroqClient(SEARCH_JSON)
    service = AIService(client=client, read_settings=False)
    for question in ["Who worked the most hours?", "which employee is least productive",
                     "rank employees by hours"]:
        outcome = se.run_search(sample_report.data, question, se.MODE_AI, service)
        assert outcome.refused and outcome.results.empty
    assert client.calls == []
    assert not se.is_ranking_request("top tasks for Phoenix")


def test_tc31_invalid_ai_filters_are_dropped_with_warnings():
    raw = {"projects": ["Atlas HR Integration"], "date_from": "2026-12-01", "date_to": "2026-11-01",
           "hours_at_least": 30, "hours_less_than": "eight", "review_status": ["weird", "INVALID"]}
    filters, warnings, unsupported = se.validate_filters(raw, ["Atlas HR Integration"])
    assert unsupported is None
    assert str(filters.date_from) == "2026-11-01" and str(filters.date_to) == "2026-12-01"
    assert filters.hours_at_least is None and filters.hours_less_than is None
    assert filters.review_status == ["INVALID"]
    assert len(warnings) == 4
    assert se.parse_filter_json("no json here") is None
    assert se.parse_filter_json('{"projects": [}') is None


def test_tc32_ai_marks_question_unsupported(sample_report):
    reply = '{"projects": [], "unsupported_reason": "This is not a record search."}'
    outcome = se.run_search(sample_report.data, "write me a poem", se.MODE_AI, fake_service(reply))
    assert outcome.refused and "not a record search" in outcome.message


def test_tc33_search_page_runs_without_exceptions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Search Records").run()
    assert not at.exception and at.metric[0].value == "240"
    at.text_input(key="search_query").input("EMP-004 2026-11-24")
    at.radio(key="search_mode").set_value("Exact keywords")
    next(b for b in at.button if b.label == "Search").click().run()
    assert not at.exception and at.metric[0].value == "2"
    next(b for b in at.button if b.label == "Entries over 12 hours").click().run()
    assert not at.exception
    assert at.metric[0].value == "5"  # example switches to rule-based search when no key is set
