"""
All numerical work is done here with Pandas. The LLM never calculates anything.

Inputs are the `data` and `project_budgets` frames produced by
utils.validation.validate_timesheet. Only rows with
include_in_calculations == True are used for totals; suspicious rows are kept
in the totals and reported separately.
"""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from utils import rag_engine
from utils.validation import INVALID, SUSPICIOUS

LONG_ENTRY_HOURS = 12.0
TOP_TASKS_FOR_AI = 8
MAX_TASK_CHARS = 120
MAX_SUSPICIOUS_IN_EMAIL = 10

METRIC_COLUMNS = [
    "project", "budget_hours", "total_hours", "entries", "avg_hours_per_entry",
    "entries_over_12h", "budget_used_pct", "remaining_hours", "remaining_pct",
    "over_budget_pct", "flagged_entries", "flagged_hours", "first_date", "last_date",
    "rag_status", "budget_note",
]


def included_rows(data: pd.DataFrame) -> pd.DataFrame:
    return data[data["include_in_calculations"]].copy()


def fmt_date(value) -> str:
    return pd.Timestamp(value).strftime("%d %b %Y")


# --------------------------------------------------------------------------- #
# Project metrics
# --------------------------------------------------------------------------- #
def compute_project_metrics(data: pd.DataFrame, project_budgets: pd.DataFrame) -> pd.DataFrame:
    """Per-project effort, budget utilisation, remaining budget and RAG status."""
    df = included_rows(data)
    if df.empty:
        return pd.DataFrame(columns=METRIC_COLUMNS)

    grouped = df.groupby("project_clean")
    metrics = grouped.agg(
        total_hours=("hours_value", "sum"),
        entries=("hours_value", "size"),
        avg_hours_per_entry=("hours_value", "mean"),
        first_date=("date_parsed", "min"),
        last_date=("date_parsed", "max"),
    )
    metrics["entries_over_12h"] = grouped["hours_value"].apply(lambda s: int((s > LONG_ENTRY_HOURS).sum()))
    flagged = df[df["review_status"] == SUSPICIOUS].groupby("project_clean")["hours_value"]
    metrics["flagged_entries"] = flagged.size().reindex(metrics.index).fillna(0).astype(int)
    metrics["flagged_hours"] = flagged.sum().reindex(metrics.index).fillna(0.0)
    metrics = metrics.reset_index().rename(columns={"project_clean": "project"})

    budgets = project_budgets[["project", "budget_hours"]]
    metrics = metrics.merge(budgets, on="project", how="left")

    metrics["total_hours"] = metrics["total_hours"].round(2)
    metrics["avg_hours_per_entry"] = metrics["avg_hours_per_entry"].round(2)
    metrics["flagged_hours"] = metrics["flagged_hours"].round(2)

    pct, remaining, remaining_pct, over_pct, status, note = [], [], [], [], [], []
    for total, budget in zip(metrics["total_hours"], metrics["budget_hours"]):
        p = rag_engine.budget_used_pct(total, budget)
        s = rag_engine.determine_rag(p, budget)
        pct.append(p)
        status.append(s)
        if s == rag_engine.BUDGET_REVIEW:
            remaining.append(math.nan)
            remaining_pct.append(math.nan)
            over_pct.append(math.nan)
            note.append("Budget is 0 hours - utilisation cannot be calculated. Budget review required.")
        else:
            remaining.append(round(budget - total, 2))
            remaining_pct.append(round(100.0 - p, 2))
            over_pct.append(round(max(p - 100.0, 0.0), 2))
            if s == rag_engine.RED:
                note.append(f"Over budget by {total - budget:,.1f} hours.")
            elif s == rag_engine.AMBER:
                note.append(f"Approaching budget: {budget - total:,.1f} hours left.")
            else:
                note.append(f"Within budget: {budget - total:,.1f} hours left.")
    metrics["budget_used_pct"] = pct
    metrics["remaining_hours"] = remaining
    metrics["remaining_pct"] = remaining_pct
    metrics["over_budget_pct"] = over_pct
    metrics["rag_status"] = status
    metrics["budget_note"] = note

    metrics["_order"] = metrics["rag_status"].map(rag_engine.STATUS_ORDER)
    metrics = metrics.sort_values(["_order", "budget_used_pct", "project"],
                                  ascending=[False, False, True]).drop(columns="_order")
    return metrics[METRIC_COLUMNS].reset_index(drop=True)


def compute_kpis(metrics: pd.DataFrame, data: pd.DataFrame) -> dict:
    """Dashboard KPI values, all calculated with Pandas."""
    budgeted = metrics[metrics["rag_status"] != rag_engine.BUDGET_REVIEW]
    avg_util = float(budgeted["budget_used_pct"].mean()) if not budgeted.empty else math.nan
    flagged = data["review_status"].isin([SUSPICIOUS, INVALID])
    return {
        "total_projects": int(metrics["project"].nunique()),
        "total_hours": float(metrics["total_hours"].sum()),
        "avg_utilization": round(avg_util, 2) if not math.isnan(avg_util) else math.nan,
        "projects_over_budget": int((metrics["rag_status"] == rag_engine.RED).sum()),
        "suspicious_entries": int(flagged.sum()),
        "suspicious_only": int((data["review_status"] == SUSPICIOUS).sum()),
        "invalid_entries": int((data["review_status"] == INVALID).sum()),
        "zero_budget_projects": int((metrics["rag_status"] == rag_engine.BUDGET_REVIEW).sum()),
        "status_counts": metrics["rag_status"].value_counts().to_dict(),
    }


# --------------------------------------------------------------------------- #
# Weekly effort and tasks
# --------------------------------------------------------------------------- #
def add_week(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["week_start"] = (out["date_parsed"] - pd.to_timedelta(out["date_parsed"].dt.weekday, unit="D")).dt.normalize()
    return out


def weekly_effort(data: pd.DataFrame) -> pd.DataFrame:
    """Hours per project per week (weeks start on Monday)."""
    df = add_week(included_rows(data))
    if df.empty:
        return pd.DataFrame(columns=["week_start", "week_label", "project", "hours", "entries"])
    weekly = (df.groupby(["week_start", "project_clean"])
                .agg(hours=("hours_value", "sum"), entries=("hours_value", "size"))
                .reset_index().rename(columns={"project_clean": "project"}))
    weekly["hours"] = weekly["hours"].round(2)
    weekly["week_label"] = "Week of " + weekly["week_start"].dt.strftime("%d %b %Y")
    return weekly[["week_start", "week_label", "project", "hours", "entries"]].sort_values(["week_start", "project"])


def available_weeks(data: pd.DataFrame) -> list[pd.Timestamp]:
    df = add_week(included_rows(data))
    return sorted(df["week_start"].dropna().unique().tolist())


def task_breakdown(data: pd.DataFrame, project: str | None = None) -> pd.DataFrame:
    """Hours and entry counts per task description, per project."""
    df = included_rows(data)
    if project is not None:
        df = df[df["project_clean"] == project]
    if df.empty:
        return pd.DataFrame(columns=["project", "task", "hours", "entries"])
    out = (df.groupby(["project_clean", "task_clean"])
             .agg(hours=("hours_value", "sum"), entries=("hours_value", "size"))
             .reset_index().rename(columns={"project_clean": "project", "task_clean": "task"}))
    out["hours"] = out["hours"].round(2)
    return out.sort_values(["project", "hours", "task"], ascending=[True, False, True]).reset_index(drop=True)


def tasks_for_prompt(data: pd.DataFrame, project: str, top_n: int = TOP_TASKS_FOR_AI) -> list[dict]:
    """The minimum task context the AI needs: top tasks by hours, truncated text, no employee IDs."""
    tasks = task_breakdown(data, project).head(top_n)
    return [
        {"task": str(t)[:MAX_TASK_CHARS], "hours": float(h), "entries": int(e)}
        for t, h, e in zip(tasks["task"], tasks["hours"], tasks["entries"])
    ]


def python_work_summary(project: str, tasks: list[dict], total_hours: float, entries: int) -> str:
    """Deterministic work summary used when AI is unavailable or rejected."""
    if not tasks:
        return f"No task descriptions are available for {project}."
    top = tasks[:4]
    listed = "; ".join(f"{t['task']} ({t['hours']:g} h)" for t in top)
    more = len(tasks) - len(top)
    extra = f" Work also covered {more} other task type(s)." if more > 0 else ""
    return (f"{project}: {entries} timesheet entries totalling {total_hours:,.1f} hours. "
            f"Most effort went to: {listed}.{extra}")


# --------------------------------------------------------------------------- #
# Risks and actions (rule-based)
# --------------------------------------------------------------------------- #
def recent_weekly_burn(data: pd.DataFrame, project: str, n_weeks: int = 2) -> float:
    """Average hours per week for the project over the last `n_weeks` weeks in the data."""
    weekly = weekly_effort(data)
    if weekly.empty:
        return 0.0
    weeks = sorted(weekly["week_start"].unique())[-n_weeks:]
    sub = weekly[(weekly["project"] == project) & (weekly["week_start"].isin(weeks))]
    return round(float(sub["hours"].sum()) / max(len(weeks), 1), 2)


def project_risks(row: pd.Series, data: pd.DataFrame) -> list[str]:
    """Python-generated risk statements for one project."""
    risks = []
    status = row["rag_status"]
    burn = recent_weekly_burn(data, row["project"])
    if status == rag_engine.BUDGET_REVIEW:
        risks.append("No budget is set (0 hours), so overspend cannot be measured. Confirm the approved budget.")
    elif status == rag_engine.RED:
        risks.append(f"Over budget by {abs(row['remaining_hours']):,.1f} hours "
                     f"({row['over_budget_pct']:.2f}% above the budget).")
        if burn > 0:
            risks.append(f"Work is still being logged at about {burn:,.1f} hours per week, so the overrun is growing.")
    elif status == rag_engine.AMBER:
        msg = f"Only {row['remaining_hours']:,.1f} budget hours remain ({row['remaining_pct']:.2f}% of budget)."
        if burn > 0:
            weeks_left = row["remaining_hours"] / burn
            msg += f" At the recent pace of {burn:,.1f} hours per week, this lasts about {weeks_left:,.1f} week(s)."
        risks.append(msg)
    else:
        if burn > 0 and row["remaining_hours"] > 0:
            weeks_left = row["remaining_hours"] / burn
            if weeks_left < 4:
                risks.append(f"Budget is under 80% used, but at {burn:,.1f} hours per week the remaining "
                             f"{row['remaining_hours']:,.1f} hours last about {weeks_left:,.1f} week(s).")
    if row["entries_over_12h"] > 0:
        n = int(row["entries_over_12h"])
        risks.append(f"{n} entr{'y' if n == 1 else 'ies'} above 12 hours need{'s' if n == 1 else ''} review.")
    if row["flagged_entries"] > 0:
        n = int(row["flagged_entries"])
        risks.append(f"{n} flagged entr{'y' if n == 1 else 'ies'} ({row['flagged_hours']:,.1f} hours) "
                     f"{'is' if n == 1 else 'are'} included in the totals pending review.")
    if not risks:
        risks.append("No budget or data-quality risks detected.")
    return risks


def suggested_actions(metrics: pd.DataFrame, data: pd.DataFrame) -> list[str]:
    actions = []
    for _, row in metrics.iterrows():
        if row["rag_status"] == rag_engine.RED:
            actions.append(f"Agree a recovery plan or a budget change request for {row['project']} "
                           f"({abs(row['remaining_hours']):,.1f} hours over budget).")
        elif row["rag_status"] == rag_engine.AMBER:
            actions.append(f"Review remaining scope for {row['project']} before the last "
                           f"{row['remaining_hours']:,.1f} budget hours are used.")
        elif row["rag_status"] == rag_engine.BUDGET_REVIEW:
            actions.append(f"Confirm and record the approved budget hours for {row['project']}.")
    n_susp = int((data["review_status"] == SUSPICIOUS).sum())
    n_inv = int((data["review_status"] == INVALID).sum())
    if n_susp:
        actions.append(f"Ask project leads to review the {n_susp} flagged timesheet entr"
                       f"{'y' if n_susp == 1 else 'ies'} before approval.")
    if n_inv:
        actions.append(f"Correct the {n_inv} invalid timesheet row(s) and upload the file again.")
    if not actions:
        actions.append("No follow-up actions required this week.")
    return actions


# --------------------------------------------------------------------------- #
# Weekly report facts (used by the AI email prompt and the template fallback)
# --------------------------------------------------------------------------- #
def build_report_facts(data: pd.DataFrame, project_budgets: pd.DataFrame,
                       issues: pd.DataFrame, week_start: pd.Timestamp) -> dict:
    """Collect every number the weekly email needs. Cumulative figures run up to the end of the week."""
    week_start = pd.Timestamp(week_start).normalize()
    week_end = week_start + timedelta(days=6)
    to_date = data[(data["date_parsed"].isna()) | (data["date_parsed"] <= week_end)].copy()
    metrics = compute_project_metrics(to_date, project_budgets)
    inc = add_week(included_rows(to_date))
    week_rows = inc[inc["week_start"] == week_start]
    week_hours = week_rows.groupby("project_clean")["hours_value"].sum().round(2)

    projects = []
    for _, row in metrics.iterrows():
        tasks_week = (week_rows[week_rows["project_clean"] == row["project"]]
                      .groupby("task_clean")["hours_value"].sum().sort_values(ascending=False).head(3))
        highlights = [f"{str(t)[:MAX_TASK_CHARS]} ({h:g} h)" for t, h in tasks_week.items()]
        projects.append({
            "project": row["project"],
            "status": row["rag_status"],
            "total_hours": float(row["total_hours"]),
            "week_hours": float(week_hours.get(row["project"], 0.0)),
            "budget_hours": float(row["budget_hours"]),
            "budget_used_pct": row["budget_used_pct"],
            "remaining_hours": row["remaining_hours"],
            "remaining_pct": row["remaining_pct"],
            "over_budget_pct": row["over_budget_pct"],
            "highlights": highlights,
            "risks": project_risks(row, to_date),
        })

    flagged = to_date[to_date["review_status"].isin([SUSPICIOUS, INVALID])]
    issue_lookup = issues.groupby("row_number")["issue"].agg(lambda s: ", ".join(sorted(set(s)))) \
        if not issues.empty else pd.Series(dtype=str)
    flagged_list = []
    for _, r in flagged.head(MAX_SUSPICIOUS_IN_EMAIL).iterrows():
        flagged_list.append({
            "entry_id": r["entry_id"].strip(),
            "project": r["project_clean"],
            "date": r["date"].strip(),
            "hours": r["hours"].strip(),
            "issue": issue_lookup.get(r["row_number"], r["review_status"]),
            "status": r["review_status"],
        })

    statuses = metrics["rag_status"].tolist()
    counts = metrics["rag_status"].value_counts().to_dict()
    budgeted = metrics[metrics["rag_status"] != rag_engine.BUDGET_REVIEW]
    return {
        "week_start": week_start,
        "week_end": week_end,
        "period_label": f"{fmt_date(week_start)} to {fmt_date(week_end)}",
        "data_from": fmt_date(inc["date_parsed"].min()) if not inc.empty else "-",
        "data_to": fmt_date(inc["date_parsed"].max()) if not inc.empty else "-",
        "overall_status": rag_engine.overall_status(statuses),
        "total_projects": len(metrics),
        "total_hours": float(metrics["total_hours"].sum()),
        "week_total_hours": float(week_hours.sum()),
        "avg_utilization": round(float(budgeted["budget_used_pct"].mean()), 2) if not budgeted.empty else math.nan,
        "counts": {s: int(counts.get(s, 0)) for s in [rag_engine.RED, rag_engine.AMBER,
                                                      rag_engine.GREEN, rag_engine.BUDGET_REVIEW]},
        "projects": projects,
        "flagged_total": int(len(flagged)),
        "flagged_suspicious": int((flagged["review_status"] == SUSPICIOUS).sum()),
        "flagged_invalid": int((flagged["review_status"] == INVALID).sum()),
        "flagged_entries": flagged_list,
        "actions": suggested_actions(metrics, to_date),
    }


def allowed_email_percentages(facts: dict) -> list[float]:
    values = [80.0, 100.0]
    if not _nan(facts["avg_utilization"]):
        values.append(facts["avg_utilization"])
    for p in facts["projects"]:
        for key in ("budget_used_pct", "remaining_pct", "over_budget_pct"):
            if not _nan(p[key]):
                values.append(float(p[key]))
    return values


def _nan(value) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def _pct(value) -> str:
    return "n/a (budget review)" if _nan(value) else f"{value:.2f}%"


def facts_to_prompt_text(facts: dict) -> str:
    """Compact, Python-computed facts for the email prompt. No employee IDs, no raw CSV."""
    c = facts["counts"]
    lines = [
        f"REPORTING WEEK: {facts['period_label']}",
        f"CUMULATIVE DATA PERIOD: {facts['data_from']} to {facts['data_to']}",
        f"OVERALL STATUS (rule: most severe project status): {facts['overall_status']}",
        (f"PORTFOLIO: {facts['total_projects']} projects | {facts['total_hours']:,.1f} hours logged to date | "
         f"{facts['week_total_hours']:,.1f} hours this week | average budget used {_pct(facts['avg_utilization'])} | "
         f"RED {c['RED']} | AMBER {c['AMBER']} | GREEN {c['GREEN']} | BUDGET REVIEW {c['BUDGET REVIEW']}"),
        "",
        "PROJECTS:",
    ]
    for p in facts["projects"]:
        if p["status"] == rag_engine.BUDGET_REVIEW:
            budget_part = (f"budget {p['budget_hours']:g} hours | budget used: not calculable | "
                           "status: BUDGET REVIEW (do not assign a colour)")
        else:
            rem = p["remaining_hours"]
            rem_text = (f"remaining {rem:,.1f} hours ({p['remaining_pct']:.2f}% of budget)" if rem >= 0
                        else f"over budget by {abs(rem):,.1f} hours ({p['over_budget_pct']:.2f}% above budget)")
            budget_part = (f"budget {p['budget_hours']:,.1f} hours | budget used {p['budget_used_pct']:.2f}% | "
                           f"{rem_text} | status {p['status']}")
        lines.append(f"- {p['project']} | hours to date {p['total_hours']:,.1f} | hours this week "
                     f"{p['week_hours']:,.1f} | {budget_part}")
        lines.append("  Work this week: " + ("; ".join(p["highlights"]) if p["highlights"] else "no entries this week"))
        lines.append("  Risks: " + " ".join(p["risks"]))
    lines.append("")
    lines.append(f"FLAGGED ENTRIES (kept for review, not removed): {facts['flagged_total']} "
                 f"({facts['flagged_suspicious']} suspicious, {facts['flagged_invalid']} invalid)")
    for f in facts["flagged_entries"]:
        lines.append(f"- {f['entry_id']} | {f['project']} | {f['date']} | {f['hours']} h | {f['issue']}")
    if facts["flagged_total"] > len(facts["flagged_entries"]):
        lines.append(f"- ... and {facts['flagged_total'] - len(facts['flagged_entries'])} more in the app")
    lines.append("")
    lines.append("RULE-BASED FOLLOW-UP ACTIONS:")
    lines.extend(f"- {a}" for a in facts["actions"])
    return "\n".join(lines)


def render_template_email(facts: dict) -> str:
    """Complete, professional email built only from Python facts (fallback when AI is unavailable)."""
    c = facts["counts"]
    out = [
        f"Subject: Weekly Project Status Report - Week of {fmt_date(facts['week_start'])} "
        f"(Overall: {facts['overall_status']})",
        "",
        "Hello all,",
        "",
        f"Please find below the project status update for the week of {facts['period_label']}.",
        "",
        f"Reporting period: {facts['period_label']}",
        f"Cumulative figures cover: {facts['data_from']} to {facts['data_to']}",
        "",
        "OVERALL SUMMARY",
        (f"Across {facts['total_projects']} projects, {facts['total_hours']:,.1f} hours have been logged to date, "
         f"including {facts['week_total_hours']:,.1f} hours this week. Average budget used across budgeted projects "
         f"is {_pct(facts['avg_utilization'])}. Overall portfolio status: {facts['overall_status']} "
         f"(RED {c['RED']}, AMBER {c['AMBER']}, GREEN {c['GREEN']}, budget review {c['BUDGET REVIEW']})."),
        "",
        "PROJECT SUMMARIES",
    ]
    for p in facts["projects"]:
        out.append("")
        out.append(f"{p['project']} - Status: {p['status']}")
        if p["status"] == rag_engine.BUDGET_REVIEW:
            out.append(f"- Hours logged to date: {p['total_hours']:,.1f} (budget: {p['budget_hours']:g} hours)")
            out.append("- Budget utilisation: not calculable - budget review required")
        else:
            out.append(f"- Hours logged to date: {p['total_hours']:,.1f} of {p['budget_hours']:,.1f} budgeted")
            out.append(f"- Budget utilisation: {p['budget_used_pct']:.2f}%")
            rem = p["remaining_hours"]
            out.append(f"- Remaining budget: {rem:,.1f} hours" if rem >= 0
                       else f"- Remaining budget: over by {abs(rem):,.1f} hours")
        out.append(f"- Hours this week: {p['week_hours']:,.1f}")
        if p["highlights"]:
            out.append("- Work this week: " + "; ".join(p["highlights"]))
    out.append("")
    out.append("IMPORTANT RISKS")
    risk_lines = [f"- {p['project']}: {r}" for p in facts["projects"] for r in p["risks"]
                  if not r.startswith("No budget or data-quality risks")]
    out.extend(risk_lines or ["- No significant risks this week."])
    out.append("")
    out.append("ENTRIES REQUIRING REVIEW")
    if facts["flagged_total"] == 0:
        out.append("- No timesheet entries are flagged this week.")
    else:
        out.append(f"{facts['flagged_total']} entr{'y is' if facts['flagged_total'] == 1 else 'ies are'} flagged "
                   "for review. They have not been removed; please confirm or correct them:")
        for f in facts["flagged_entries"]:
            out.append(f"- {f['entry_id']} ({f['project']}, {f['date']}, {f['hours']} h): {f['issue']}")
        if facts["flagged_total"] > len(facts["flagged_entries"]):
            out.append(f"- ...and {facts['flagged_total'] - len(facts['flagged_entries'])} more (see the "
                       "Data Quality page).")
    out.append("")
    out.append("RECOMMENDED FOLLOW-UP ACTIONS")
    out.extend(f"{i}. {a}" for i, a in enumerate(facts["actions"], start=1))
    out.extend([
        "",
        "All figures and statuses were calculated from the submitted timesheets using fixed rules "
        "(GREEN below 80% of budget, AMBER 80-100%, RED above 100%).",
        "",
        "Regards,",
        "Project Management Office",
    ])
    return "\n".join(out)
