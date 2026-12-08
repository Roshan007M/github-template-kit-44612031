"""
CSV loading and data-quality validation for timesheet files.

Principles
----------
* The original values are never changed. Every uploaded value is kept as text
  in its original column; parsed values live in separate helper columns.
* Nothing is removed silently. Every problem becomes a row in the `issues`
  table with a severity:
    - INVALID     the row cannot be used in calculations (e.g. negative hours).
                  It is excluded from totals and listed for review.
    - SUSPICIOUS  the row is used in calculations but needs human review
                  (e.g. 24 hours logged in one entry).
    - WARNING     a data-quality note that does not affect calculations
                  (e.g. missing task description).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

REQUIRED_COLUMNS = ["entry_id", "employee", "project", "task", "date", "hours", "budget_hours"]

INVALID = "INVALID"
SUSPICIOUS = "SUSPICIOUS"
WARNING = "WARNING"
SEVERITY_RANK = {INVALID: 3, SUSPICIOUS: 2, WARNING: 1}

# Issue types
MISSING_VALUE = "Missing value"
DUPLICATE_ENTRY = "Duplicate entry"
DUPLICATE_ID = "Duplicate entry ID"
INVALID_DATE = "Invalid date"
FUTURE_DATE = "Future date"
INVALID_HOURS = "Invalid hours"
NEGATIVE_HOURS = "Negative hours"
IMPOSSIBLE_HOURS = "Hours above 24"
HOURS_24 = "24-hour entry"
OVER_12_HOURS = "Entry above 12 hours"
DAILY_TOTAL_OVER_12 = "Daily total above 12 hours"
ZERO_HOURS = "Zero hours"
INVALID_BUDGET = "Invalid budget"
INCONSISTENT_BUDGET = "Inconsistent budget"
MISSING_TASK = "Missing task description"

NO_TASK_LABEL = "(no description)"
MAX_HOURS_PER_ENTRY = 24.0
LONG_DAY_HOURS = 12.0

# Columns where a blank value makes the row unusable for calculations
CRITICAL_COLUMNS = ["entry_id", "project", "date", "hours", "budget_hours"]

ISSUE_COLUMNS = ["row_number", "entry_id", "project", "issue", "severity", "detail"]


@dataclass
class ValidationReport:
    """Result of loading and validating one CSV file."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    data: pd.DataFrame | None = None
    issues: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=ISSUE_COLUMNS))
    project_budgets: pd.DataFrame = field(default_factory=pd.DataFrame)
    total_rows: int = 0

    @property
    def included_rows(self) -> int:
        if self.data is None:
            return 0
        return int(self.data["include_in_calculations"].sum())

    @property
    def invalid_rows(self) -> int:
        if self.data is None:
            return 0
        return int((self.data["review_status"] == INVALID).sum())

    @property
    def suspicious_rows(self) -> int:
        if self.data is None:
            return 0
        return int((self.data["review_status"] == SUSPICIOUS).sum())

    @property
    def rows_needing_review(self) -> int:
        """Rows flagged INVALID or SUSPICIOUS (the 'Suspicious Entries' KPI)."""
        return self.invalid_rows + self.suspicious_rows


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def read_csv_bytes(raw: bytes) -> tuple[pd.DataFrame | None, str | None]:
    """Read CSV bytes into a DataFrame of strings. Returns (df, error_message)."""
    if raw is None or len(raw.strip()) == 0:
        return None, "The uploaded file is empty (0 bytes). Please upload a CSV file with a header row and data."

    last_error = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            df = pd.read_csv(
                io.BytesIO(raw),
                dtype=str,
                keep_default_na=False,
                encoding=encoding,
                skipinitialspace=True,
            )
            return df, None
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError:
            return None, "The uploaded file is empty. Please upload a CSV file with a header row and data."
        except pd.errors.ParserError as exc:
            return None, f"The file could not be read as CSV. Check that it is comma-separated. Details: {exc}"
        except Exception as exc:  # noqa: BLE001 - any read failure must become a clear message
            return None, f"The file could not be read: {type(exc).__name__}: {exc}"
    return None, f"The file encoding is not supported (expected UTF-8). Details: {last_error}"


def _normalise_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Lower-case and trim column names. Returns (df, errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    mapping = {col: str(col).strip().lower().replace(" ", "_") for col in df.columns}
    normalised = list(mapping.values())
    duplicates = sorted({c for c in normalised if normalised.count(c) > 1})
    if duplicates:
        errors.append(f"The file has duplicate column names: {', '.join(duplicates)}.")
        return df, errors, warnings
    df = df.rename(columns=mapping)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(
            "Missing required column(s): " + ", ".join(missing)
            + ". Required columns are: " + ", ".join(REQUIRED_COLUMNS) + "."
        )
    extra = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    if extra and not missing:
        warnings.append("Extra column(s) were found and ignored in calculations: " + ", ".join(extra) + ".")
    return df, errors, warnings


def _parse_dates(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse ISO dates first, then DD-MM-YYYY / DD/MM/YYYY. Returns (dates, used_day_first)."""
    text = series.astype(str).str.strip()
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    day_first = pd.Series(False, index=series.index)
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        remaining = parsed.isna() & (text != "")
        if not remaining.any():
            break
        attempt = pd.to_datetime(text[remaining], format=fmt, errors="coerce")
        filled = attempt.notna()
        parsed.loc[attempt[filled].index] = attempt[filled]
        if fmt != "%Y/%m/%d":
            day_first.loc[attempt[filled].index] = True
    return parsed, day_first


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_timesheet(raw: bytes, today: date | None = None) -> ValidationReport:
    """Load and validate CSV bytes. Never raises for bad input; returns a report."""
    today = today or date.today()
    df, read_error = read_csv_bytes(raw)
    if read_error:
        return ValidationReport(ok=False, errors=[read_error])

    if df is None or len(df.columns) == 0:
        return ValidationReport(ok=False, errors=["The uploaded file has no columns."])

    df, col_errors, warnings = _normalise_columns(df)
    if col_errors:
        return ValidationReport(ok=False, errors=col_errors, warnings=warnings, total_rows=len(df))

    if len(df) == 0:
        return ValidationReport(
            ok=False,
            errors=["The file has a header row but no timesheet entries. Add at least one data row."],
            total_rows=0,
        )

    data = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        data[col] = data[col].astype(str)
    data.insert(0, "row_number", range(2, len(data) + 2))  # line number in the CSV file

    issues: list[dict] = []

    def flag(mask: pd.Series, issue: str, severity: str, detail) -> None:
        for idx in data.index[mask.fillna(False).astype(bool)]:
            row = data.loc[idx]
            issues.append({
                "row_number": int(row["row_number"]),
                "entry_id": row["entry_id"].strip(),
                "project": row["project"].strip(),
                "issue": issue,
                "severity": severity,
                "detail": detail(row) if callable(detail) else detail,
                "_index": idx,
            })

    stripped = {col: data[col].str.strip() for col in REQUIRED_COLUMNS}
    blank = {col: stripped[col] == "" for col in REQUIRED_COLUMNS}

    # ---- Missing values -------------------------------------------------- #
    for col in CRITICAL_COLUMNS:
        flag(blank[col], MISSING_VALUE, INVALID,
             f"'{col}' is blank, so this entry cannot be used in calculations.")
    flag(blank["employee"], MISSING_VALUE, WARNING,
         "'employee' is blank. The entry is still counted; please add the masked employee ID.")
    flag(blank["task"], MISSING_TASK, WARNING,
         f"Task description is blank. Shown as '{NO_TASK_LABEL}' in summaries.")

    # ---- Parsed helper columns (originals stay untouched) ---------------- #
    data["date_parsed"], day_first = _parse_dates(data["date"])
    data["hours_value"] = pd.to_numeric(stripped["hours"], errors="coerce")
    data["budget_value"] = pd.to_numeric(stripped["budget_hours"], errors="coerce")

    # ---- Dates ----------------------------------------------------------- #
    bad_date = data["date_parsed"].isna() & ~blank["date"]
    flag(bad_date, INVALID_DATE, INVALID,
         lambda r: f"'{r['date']}' is not a valid date. Use YYYY-MM-DD (for example 2026-11-30).")
    future = data["date_parsed"].notna() & (data["date_parsed"].dt.date > today)
    flag(future, FUTURE_DATE, SUSPICIOUS,
         lambda r: f"Date {r['date']} is in the future. Please confirm it was entered correctly.")
    if day_first.any():
        warnings.append(
            f"{int(day_first.sum())} date(s) were not in YYYY-MM-DD format and were read as day-first "
            "(DD-MM-YYYY). Please confirm this is correct."
        )

    # ---- Hours ----------------------------------------------------------- #
    hours = data["hours_value"]
    non_numeric_hours = hours.isna() & ~blank["hours"]
    flag(non_numeric_hours, INVALID_HOURS, INVALID,
         lambda r: f"Hours value '{r['hours']}' is not a number.")
    flag(hours < 0, NEGATIVE_HOURS, INVALID,
         lambda r: f"Hours value {r['hours']} is negative. Hours must be zero or more.")
    flag(hours > MAX_HOURS_PER_ENTRY, IMPOSSIBLE_HOURS, INVALID,
         lambda r: f"{r['hours']} hours in one entry is more than 24 hours and is not possible.")
    flag(hours == MAX_HOURS_PER_ENTRY, HOURS_24, SUSPICIOUS,
         "24 hours logged in a single entry. Kept in totals and unchanged; please verify with the project lead.")
    flag((hours > LONG_DAY_HOURS) & (hours < MAX_HOURS_PER_ENTRY), OVER_12_HOURS, SUSPICIOUS,
         lambda r: f"{r['hours']} hours logged in one entry (more than 12). Kept in totals; please review.")
    flag(hours == 0, ZERO_HOURS, WARNING, "Zero hours logged. The entry does not change any totals.")
    if non_numeric_hours.sum() > len(data) / 2:
        warnings.append("Most values in the 'hours' column are not numbers. Check the column contents.")

    # ---- Budget ---------------------------------------------------------- #
    budget = data["budget_value"]
    flag(budget.isna() & ~blank["budget_hours"], INVALID_BUDGET, INVALID,
         lambda r: f"Budget value '{r['budget_hours']}' is not a number.")
    flag(budget < 0, INVALID_BUDGET, INVALID,
         lambda r: f"Budget value {r['budget_hours']} is negative. Budgets must be zero or more.")

    # ---- Duplicates ------------------------------------------------------ #
    id_present = ~blank["entry_id"]
    exact_dup = data.duplicated(subset=REQUIRED_COLUMNS, keep="first") & id_present
    first_seen = data[id_present].groupby(stripped["entry_id"][id_present])["row_number"].transform("min")
    first_row = pd.Series(pd.NA, index=data.index)
    first_row.loc[first_seen.index] = first_seen
    flag(exact_dup, DUPLICATE_ENTRY, INVALID,
         lambda r: f"Exact copy of the entry on CSV row {int(first_row[r.name])}. "
                   "Excluded from totals to avoid double counting.")
    id_dup_all = stripped["entry_id"].duplicated(keep=False) & id_present
    id_collision = id_dup_all & ~exact_dup
    # Only flag collisions when the rows are not just exact copies of each other
    collision_ids = set(stripped["entry_id"][id_collision])
    really_different = stripped["entry_id"].isin(
        [i for i in collision_ids
         if data[stripped["entry_id"] == i].drop_duplicates(subset=REQUIRED_COLUMNS).shape[0] > 1]
    ) & id_present & ~exact_dup
    flag(really_different, DUPLICATE_ID, SUSPICIOUS,
         lambda r: f"Entry ID '{r['entry_id'].strip()}' is used by more than one different entry. "
                   "All versions are kept in totals; please confirm which is correct.")
    exact_original = id_dup_all & ~exact_dup & ~really_different
    flag(exact_original, DUPLICATE_ID, SUSPICIOUS,
         "This entry was submitted more than once. This copy is counted; the later copies are excluded.")

    # ---- Inclusion flag so far (rows with any INVALID issue are excluded) -- #
    invalid_idx = {i["_index"] for i in issues if i["severity"] == INVALID}
    included = ~data.index.isin(list(invalid_idx))

    # ---- Daily totals above 12 hours (several entries, same employee and day) #
    usable = included & ~blank["employee"] & data["date_parsed"].notna()
    if usable.any():
        group_keys = [stripped["employee"][usable], data.loc[usable, "date_parsed"]]
        daily_total = data.loc[usable, "hours_value"].groupby(group_keys).transform("sum")
        daily_count = data.loc[usable, "hours_value"].groupby(group_keys).transform("count")
        over = (daily_total > LONG_DAY_HOURS) & (daily_count > 1)
        mask = pd.Series(False, index=data.index)
        mask.loc[over[over].index] = True
        totals = pd.Series(0.0, index=data.index)
        totals.loc[daily_total.index] = daily_total
        flag(mask, DAILY_TOTAL_OVER_12, SUSPICIOUS,
             lambda r: f"Entries for this employee on {r['date']} add up to {totals[r.name]:g} hours "
                       "(more than 12). Kept in totals; please review.")

    # ---- Project budgets ------------------------------------------------- #
    budget_rows = data[included & data["budget_value"].notna()]
    budget_records = []
    for project, grp in budget_rows.groupby(stripped["project"][budget_rows.index]):
        counts = grp["budget_value"].value_counts()
        top = counts[counts == counts.max()].index.max()  # most common, ties -> larger value
        values = sorted(grp["budget_value"].unique().tolist())
        consistent = len(values) == 1
        budget_records.append({
            "project": project,
            "budget_hours": float(top),
            "budget_values_found": ", ".join(f"{v:g}" for v in values),
            "consistent": consistent,
        })
        if not consistent:
            off = grp.index[grp["budget_value"] != top]
            mask = pd.Series(False, index=data.index)
            mask.loc[off] = True
            flag(mask, INCONSISTENT_BUDGET, WARNING,
                 lambda r, p=project, t=top: f"Budget {r['budget_hours']} differs from the most common budget "
                                             f"for '{p}' ({t:g}). The value {t:g} is used for calculations.")
            warnings.append(
                f"Project '{project}' has different budget_hours values ({', '.join(f'{v:g}' for v in values)}). "
                f"Using the most common value: {top:g}."
            )
    project_budgets = pd.DataFrame(
        budget_records, columns=["project", "budget_hours", "budget_values_found", "consistent"]
    )

    zero_budget = project_budgets.loc[project_budgets["budget_hours"] == 0, "project"].tolist()
    for project in zero_budget:
        warnings.append(
            f"Project '{project}' has a budget of 0 hours. Budget used % cannot be calculated; "
            "the project is marked BUDGET REVIEW."
        )

    # ---- Assemble -------------------------------------------------------- #
    issues_df = pd.DataFrame(issues)
    if issues_df.empty:
        issues_df = pd.DataFrame(columns=ISSUE_COLUMNS + ["_index"])

    status = pd.Series("OK", index=data.index)
    notes = pd.Series("", index=data.index)
    if not issues_df.empty:
        ranked = issues_df.assign(rank=issues_df["severity"].map(SEVERITY_RANK))
        worst = ranked.groupby("_index")["rank"].max()
        rank_to_sev = {v: k for k, v in SEVERITY_RANK.items()}
        status.loc[worst.index] = worst.map(rank_to_sev)
        ranked["note"] = ranked["severity"] + ": " + ranked["detail"]
        joined = ranked.groupby("_index")["note"].agg("; ".join)
        notes.loc[joined.index] = joined

    data["review_status"] = status
    data["review_notes"] = notes
    data["include_in_calculations"] = data["review_status"] != INVALID
    data["project_clean"] = stripped["project"]
    data["task_clean"] = stripped["task"].where(~blank["task"], NO_TASK_LABEL)

    errors: list[str] = []
    if not data["include_in_calculations"].any():
        errors.append("No valid timesheet rows remain after validation. Fix the issues listed below and upload again.")

    if data["review_status"].eq(INVALID).any():
        warnings.insert(0,
            f"{int(data['review_status'].eq(INVALID).sum())} row(s) are invalid and were excluded from calculations. "
            "They are listed under Invalid Records for review."
        )
    if data["review_status"].eq(SUSPICIOUS).any():
        warnings.insert(0,
            f"{int(data['review_status'].eq(SUSPICIOUS).sum())} row(s) are suspicious. They are kept in all totals "
            "and flagged for human review."
        )

    issues_out = issues_df.drop(columns=["_index"]).sort_values(["row_number", "severity"]).reset_index(drop=True)
    return ValidationReport(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        data=data,
        issues=issues_out,
        project_budgets=project_budgets,
        total_rows=len(data),
    )


def reviewed_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """All original rows and values, plus review columns. Nothing is removed."""
    out = data[REQUIRED_COLUMNS].copy()
    out["review_status"] = data["review_status"]
    out["include_in_calculations"] = data["include_in_calculations"]
    out["review_notes"] = data["review_notes"]
    return out
