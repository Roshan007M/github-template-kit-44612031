"""
Generate the synthetic sample dataset (data/timesheets.csv) and the small
edge-case CSV files used for manual testing (data/test_cases/*.csv).

All data is synthetic. Employee IDs are masked codes (EMP-001 ... EMP-015)
and do not refer to real people.

Usage (from the project root, Windows PowerShell or Command Prompt):
    python scripts\\generate_dataset.py

The generator is deterministic (fixed random seed), so running it again
produces exactly the same files.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 59
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TEST_CASE_DIR = DATA_DIR / "test_cases"

START_DATE = date(2026, 11, 2)  # Monday
END_DATE = date(2026, 12, 4)  # Friday
NORMAL_DAILY_CAP = 10.0  # normal entries never push an employee-day above this

# name, budget_hours, target_total_hours, number_of_entries, team, weekly_weights, tasks
PROJECTS = [
    (
        "Apollo CRM Revamp", 400, 262.0, 45,
        ["EMP-001", "EMP-002", "EMP-003", "EMP-013"],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [
            "Lead management screen redesign",
            "Customer 360 view API development",
            "Sales pipeline report build",
            "CRM data model review",
            "User acceptance testing support",
            "Email campaign integration",
            "Role-based access configuration",
            "Bug fixing from sprint review",
        ],
    ),
    (
        "Atlas HR Integration", 500, 189.5, 30,
        ["EMP-009", "EMP-010", "EMP-014"],
        [0.10, 0.15, 0.20, 0.25, 0.30],
        [
            "Payroll system interface mapping",
            "Leave management API integration",
            "Employee master data sync job",
            "Integration test case preparation",
            "Requirements workshop with HR team",
            "Error handling for sync failures",
        ],
    ),
    (
        "Orion Data Migration", 260, 234.5, 35,
        ["EMP-004", "EMP-006", "EMP-015"],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [
            "Legacy schema analysis",
            "ETL pipeline development",
            "Data validation scripts for customer table",
            "Migration dry run",
            "Reconciliation report preparation",
            "Performance tuning of bulk loads",
            "Cutover plan documentation",
        ],
    ),
    (
        "Zephyr Analytics Portal", 300, 292.0, 40,
        ["EMP-002", "EMP-004", "EMP-005", "EMP-013"],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [
            "KPI definition workshop",
            "Dashboard wireframe design",
            "Data warehouse view creation",
            "Interactive chart development",
            "Row-level security setup",
            "Portal performance testing",
            "Stakeholder demo preparation",
            "Dashboard performance tuning",
        ],
    ),
    (
        "Phoenix Mobile App", 220, 268.5, 40,
        ["EMP-003", "EMP-007", "EMP-008", "EMP-015"],
        [0.15, 0.18, 0.20, 0.22, 0.25],
        [
            "Login and onboarding screens",
            "Push notification service",
            "Offline sync implementation",
            "API integration for order history",
            "Release candidate regression testing",
            "App store submission preparation",
            "Crash analytics investigation",
            "UI polish from design review",
        ],
    ),
    (
        "Helix Security Audit", 150, 163.0, 25,
        ["EMP-010", "EMP-011", "EMP-012"],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [
            "Threat modelling session",
            "Vulnerability scan execution",
            "Firewall rule review",
            "Access control audit",
            "Security findings report drafting",
            "Remediation follow-up meetings",
        ],
    ),
    (
        "Nimbus Cloud Upgrade", 0, 141.0, 25,
        ["EMP-006", "EMP-009", "EMP-014"],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [
            "Cloud cost assessment",
            "Kubernetes cluster upgrade planning",
            "Infrastructure-as-code updates",
            "Backup and restore testing",
            "Monitoring dashboard setup",
        ],
    ),
]

# Deliberate edge cases. These are fixed so the sample always contains them.
SPECIAL_ENTRIES = [
    # Entries above 12 hours in a single entry
    ("Phoenix Mobile App", "EMP-007", date(2026, 11, 12), 13.5,
     "Emergency hotfix for login crash on Android"),
    ("Phoenix Mobile App", "EMP-008", date(2026, 11, 26), 14.0,
     "Release candidate regression testing"),
    ("Zephyr Analytics Portal", "EMP-005", date(2026, 12, 1), 13.0,
     "Dashboard performance tuning before demo"),
    ("Helix Security Audit", "EMP-012", date(2026, 11, 20), 16.0,
     "Vulnerability remediation verification"),
    # A date with a 24-hour logged entry
    ("Helix Security Audit", "EMP-011", date(2026, 11, 19), 24.0,
     "Penetration test execution - overnight run"),
    # Two normal-looking entries that add up to more than 12 hours on one day
    ("Orion Data Migration", "EMP-004", date(2026, 11, 24), 7.5,
     "Data validation scripts for customer table"),
    ("Zephyr Analytics Portal", "EMP-004", date(2026, 11, 24), 6.0,
     "KPI definition workshop"),
]

HOUR_CHOICES = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5]
MIN_NORMAL_HOURS = 1.5
MAX_NORMAL_HOURS = 9.0


def working_days() -> list[date]:
    days = []
    current = START_DATE
    while current <= END_DATE:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def week_buckets(days: list[date]) -> list[list[date]]:
    buckets: dict[date, list[date]] = {}
    for d in days:
        monday = d - timedelta(days=d.weekday())
        buckets.setdefault(monday, []).append(d)
    return [buckets[k] for k in sorted(buckets)]


def normal_hours(rng: random.Random, count: int, target: float) -> list[float]:
    """Draw `count` realistic hour values that sum exactly to `target`."""
    hours = [rng.choice(HOUR_CHOICES) for _ in range(count)]
    diff = round((target - sum(hours)) * 2)  # number of 0.5-hour steps
    guard = 0
    while diff != 0 and guard < 100_000:
        guard += 1
        i = rng.randrange(count)
        if diff > 0 and hours[i] + 0.5 <= MAX_NORMAL_HOURS:
            hours[i] += 0.5
            diff -= 1
        elif diff < 0 and hours[i] - 0.5 >= MIN_NORMAL_HOURS:
            hours[i] -= 0.5
            diff += 1
    if diff != 0:
        raise RuntimeError("Could not reach the target hours; adjust the configuration.")
    return hours


def build_sample() -> pd.DataFrame:
    rng = random.Random(SEED)
    days = working_days()
    weeks = week_buckets(days)
    load: dict[tuple[str, date], float] = {}
    rows = []

    for project, employee, day, hours, task in SPECIAL_ENTRIES:
        load[(employee, day)] = load.get((employee, day), 0.0) + hours

    for name, budget, target, n_entries, team, weights, tasks in PROJECTS:
        specials = [s for s in SPECIAL_ENTRIES if s[0] == name]
        for _, employee, day, hours, task in specials:
            rows.append({"employee": employee, "project": name, "task": task,
                         "date": day, "hours": hours, "budget_hours": budget})

        n_normal = n_entries - len(specials)
        normal_target = target - sum(s[3] for s in specials)
        for hours in normal_hours(rng, n_normal, normal_target):
            placed = False
            for _ in range(500):
                week = rng.choices(weeks, weights=weights, k=1)[0]
                day = rng.choice(week)
                employee = rng.choice(team)
                if load.get((employee, day), 0.0) + hours <= NORMAL_DAILY_CAP:
                    load[(employee, day)] = load.get((employee, day), 0.0) + hours
                    rows.append({"employee": employee, "project": name,
                                 "task": rng.choice(tasks), "date": day,
                                 "hours": hours, "budget_hours": budget})
                    placed = True
                    break
            if not placed:
                raise RuntimeError(f"Could not place an entry for {name}.")

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "project", "employee", "hours"], kind="mergesort")
    df = df.reset_index(drop=True)
    df.insert(0, "entry_id", [f"TS-{i:04d}" for i in range(1, len(df) + 1)])
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df[["entry_id", "employee", "project", "task", "date", "hours", "budget_hours"]]


def write_test_cases(sample: pd.DataFrame) -> None:
    TEST_CASE_DIR.mkdir(parents=True, exist_ok=True)
    base = sample.head(30).copy()

    # 1. Completely empty file (0 bytes)
    (TEST_CASE_DIR / "01_empty.csv").write_bytes(b"")

    # 2. Header row only
    sample.head(0).to_csv(TEST_CASE_DIR / "02_headers_only.csv", index=False)

    # 3. Missing required column
    base.drop(columns=["budget_hours"]).to_csv(
        TEST_CASE_DIR / "03_missing_budget_column.csv", index=False)

    # 4. Duplicate entry IDs (two exact duplicates and one ID reused for a different row)
    dup = pd.concat([base, base.iloc[[0, 5]]], ignore_index=True)
    dup.loc[len(dup)] = ["TS-0010", "EMP-099", "Apollo CRM Revamp",
                         "Sales pipeline report build", "2026-11-05", 3.0, 400]
    dup.to_csv(TEST_CASE_DIR / "04_duplicate_ids.csv", index=False)

    # 5. Invalid dates
    bad_dates = base.copy()
    bad_dates.loc[2, "date"] = "2026-02-30"
    bad_dates.loc[4, "date"] = "not-a-date"
    bad_dates.loc[6, "date"] = ""
    bad_dates.to_csv(TEST_CASE_DIR / "05_invalid_dates.csv", index=False)

    # 6. Negative, non-numeric and impossible hours
    bad_hours = base.copy()
    bad_hours["hours"] = bad_hours["hours"].astype(object)
    bad_hours.loc[1, "hours"] = -4
    bad_hours.loc[3, "hours"] = "eight"
    bad_hours.loc[5, "hours"] = 30
    bad_hours.to_csv(TEST_CASE_DIR / "06_invalid_hours.csv", index=False)

    # 7. RAG threshold boundaries (exactly 80%, exactly 100%, just above/below)
    boundary = pd.DataFrame([
        ["B-001", "EMP-101", "Project Just Under 80", "Design work", "2026-11-02", 79.5, 100],
        ["B-002", "EMP-102", "Project Exactly 80", "Design work", "2026-11-02", 80.0, 100],
        ["B-003", "EMP-103", "Project Exactly 100", "Build work", "2026-11-03", 100.0, 100],
        ["B-004", "EMP-104", "Project Just Over 100", "Build work", "2026-11-03", 100.5, 100],
        ["B-005", "EMP-105", "Project Zero Budget", "Planning", "2026-11-04", 6.0, 0],
    ], columns=sample.columns)
    # Spread the large values across several rows so each row stays realistic
    rows = []
    counter = 1
    for _, r in boundary.iterrows():
        remaining = float(r["hours"])
        day = date(2026, 11, 2)
        while remaining > 0:
            h = min(8.0, remaining)
            rows.append([f"B-{counter:03d}", r["employee"], r["project"], r["task"],
                         day.strftime("%Y-%m-%d"), h, r["budget_hours"]])
            counter += 1
            remaining = round(remaining - h, 2)
            day += timedelta(days=1)
    pd.DataFrame(rows, columns=sample.columns).to_csv(
        TEST_CASE_DIR / "07_rag_boundaries.csv", index=False)

    # 8. Missing values (task, employee, hours and budget)
    missing = base.copy()
    missing["hours"] = missing["hours"].astype(object)
    missing["budget_hours"] = missing["budget_hours"].astype(object)
    missing.loc[0, "task"] = ""
    missing.loc[2, "employee"] = ""
    missing.loc[7, "hours"] = ""
    missing.loc[9, "budget_hours"] = ""
    missing.to_csv(TEST_CASE_DIR / "08_missing_values.csv", index=False)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sample = build_sample()
    sample.to_csv(DATA_DIR / "timesheets.csv", index=False)
    write_test_cases(sample)

    totals = sample.groupby("project").agg(hours=("hours", "sum"),
                                           budget=("budget_hours", "first"),
                                           entries=("entry_id", "count"))
    print(f"Wrote {len(sample)} rows to {DATA_DIR / 'timesheets.csv'}")
    print(totals.to_string())


if __name__ == "__main__":
    main()
