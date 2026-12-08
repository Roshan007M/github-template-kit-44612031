"""
Record search for the timesheet data.

Two modes:
* Exact keywords  - pure Pandas text match, works without an API key.
* Rule-based      - pure Python reads simple phrases ("over 12 hours", "Helix",
                    "suspicious", "in November", "last week"). Works without a key
                    and is the fallback when AI search fails.
* AI search       - Groq turns a plain-English question into a small JSON filter
                    (projects, dates, hour limits, review status, task words).
                    Pandas applies the filter. The AI never sees any timesheet rows
                    and never counts or totals anything.

Privacy and responsible-AI rules
* Employee IDs and entry IDs typed in the question are removed locally before the
  question is sent to Groq, and applied as filters by Python.
* Requests to rank or judge employees are refused.
* The AI's filter is validated: unknown projects, bad dates, impossible hours and
  unknown statuses are dropped with a warning. If the AI fails or returns
  something unusable, rule-based search is used instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from utils.validation import INVALID, REQUIRED_COLUMNS, SUSPICIOUS

MODE_AI = "ai"
MODE_RULES = "rules"
MODE_KEYWORD = "keyword"
REVIEW_STATUSES = ["OK", SUSPICIOUS, INVALID]
SEARCH_COLUMNS = ["entry_id", "employee", "project", "task", "date", "hours", "review_status", "review_notes"]
RESULT_COLUMNS = ["row_number"] + REQUIRED_COLUMNS + ["review_status", "review_notes"]
MAX_QUERY_CHARS = 300
MAX_KEYWORDS = 5

RANKING_REFUSAL = (
    "This app does not rank, compare or judge individual employees, so that search is not supported. "
    "You can still look up records, for example \"entries for EMP-004 in November\" or "
    "\"suspicious entries for Helix Security Audit\"."
)
_PEOPLE = re.compile(r"\b(who|whom|whose|employees?|people|persons?|staff|workers?|team members?|someone)\b",
                     re.IGNORECASE)
_RANKING = re.compile(r"\b(most|least|top|best|worst|rank|ranks|ranking|highest|lowest|productive|productivity|"
                      r"lazy|slacking|slack|underperform\w*|performance|compare|comparison|leaderboard)\b",
                      re.IGNORECASE)


@dataclass
class SearchFilters:
    """A validated, structured search. Every field is optional."""

    projects: list[str] = field(default_factory=list)
    employees: list[str] = field(default_factory=list)
    entry_ids: list[str] = field(default_factory=list)
    task_keywords: list[str] = field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None
    hours_greater_than: float | None = None
    hours_at_least: float | None = None
    hours_less_than: float | None = None
    hours_at_most: float | None = None
    review_status: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not any([self.projects, self.employees, self.entry_ids, self.task_keywords, self.date_from,
                        self.date_to, self.review_status]) and all(
            v is None for v in [self.hours_greater_than, self.hours_at_least, self.hours_less_than,
                                self.hours_at_most])

    def describe(self) -> list[tuple[str, str]]:
        """Human-readable list of the filters, for showing what was understood."""
        rows = []
        if self.projects:
            rows.append(("Project", ", ".join(self.projects)))
        if self.employees:
            rows.append(("Employee ID", ", ".join(self.employees)))
        if self.entry_ids:
            rows.append(("Entry ID", ", ".join(self.entry_ids)))
        if self.task_keywords:
            rows.append(("Task contains (any of)", ", ".join(self.task_keywords)))
        if self.date_from:
            rows.append(("Date from", self.date_from.isoformat()))
        if self.date_to:
            rows.append(("Date to", self.date_to.isoformat()))
        if self.hours_greater_than is not None:
            rows.append(("Hours greater than", f"{self.hours_greater_than:g}"))
        if self.hours_at_least is not None:
            rows.append(("Hours at least", f"{self.hours_at_least:g}"))
        if self.hours_less_than is not None:
            rows.append(("Hours less than", f"{self.hours_less_than:g}"))
        if self.hours_at_most is not None:
            rows.append(("Hours at most", f"{self.hours_at_most:g}"))
        if self.review_status:
            rows.append(("Review status", ", ".join(self.review_status)))
        return rows


@dataclass
class SearchOutcome:
    results: pd.DataFrame
    mode_used: str
    filters: SearchFilters | None = None
    warnings: list[str] = field(default_factory=list)
    message: str = ""
    refused: bool = False
    sent_to_ai: str = ""
    model: str = ""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def result_view(data: pd.DataFrame) -> pd.DataFrame:
    return data[RESULT_COLUMNS].copy()


def summarise_results(results: pd.DataFrame, data: pd.DataFrame) -> dict:
    """Counts and totals for the matched rows, calculated with Pandas."""
    if results.empty:
        return {"records": 0, "hours": 0.0, "hours_in_totals": 0.0, "projects": 0, "flagged": 0}
    matched = data.loc[results.index]
    hours = matched["hours_value"].fillna(0.0)
    return {
        "records": int(len(matched)),
        "hours": round(float(hours.sum()), 2),
        "hours_in_totals": round(float(hours[matched["include_in_calculations"]].sum()), 2),
        "projects": int(matched["project_clean"].replace("", pd.NA).dropna().nunique()),
        "flagged": int(matched["review_status"].isin([SUSPICIOUS, INVALID]).sum()),
    }


def is_ranking_request(query: str) -> bool:
    """True when the question asks to rank, compare or judge people."""
    return bool(_PEOPLE.search(query) and _RANKING.search(query))


def extract_identifiers(query: str, data: pd.DataFrame) -> tuple[str, list[str], list[str]]:
    """Find employee IDs and entry IDs from the data inside the question.

    Returns (masked_query, employee_ids, entry_ids). The masked query has the IDs
    replaced by neutral words, so no identifier is sent to the AI.
    """
    masked = query
    found: dict[str, list[str]] = {"employee": [], "entry_id": []}
    for column, placeholder in (("employee", "[an employee]"), ("entry_id", "[an entry]")):
        values = sorted({str(v).strip() for v in data[column] if str(v).strip()}, key=len, reverse=True)
        for value in values:
            pattern = re.compile(rf"(?<![\w-]){re.escape(value)}(?![\w-])", re.IGNORECASE)
            if pattern.search(masked):
                found[column].append(value)
                masked = pattern.sub(placeholder, masked)
    return masked, sorted(found["employee"]), sorted(found["entry_id"])


def keyword_search(data: pd.DataFrame, query: str) -> pd.DataFrame:
    """Every word must appear in at least one searchable column (case-insensitive).
    Words in double quotes are kept together as one phrase."""
    terms = []
    for quoted, word in re.findall(r'"([^"]+)"|(\S+)', query or ""):
        term = (quoted or word).strip().strip('"')
        if term:
            terms.append(term)
    if not terms:
        return result_view(data).iloc[0:0]
    haystack = data[SEARCH_COLUMNS].astype(str).agg(" | ".join, axis=1).str.lower()
    mask = pd.Series(True, index=data.index)
    for term in terms:
        mask &= haystack.str.contains(term.lower(), regex=False)
    return result_view(data[mask]).sort_values(["date", "entry_id"], kind="mergesort")


def parse_filter_json(text: str | None) -> dict | None:
    """Pull the first JSON object out of the AI response. Returns None if there is none."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _as_hours(value, name: str, warnings: list[str]) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        warnings.append(f"Ignored '{name}': '{value}' is not a number.")
        return None
    if number < 0 or number > 24:
        warnings.append(f"Ignored '{name}': {number:g} is outside 0-24 hours.")
        return None
    return number


def _as_date(value, name: str, warnings: list[str]) -> date | None:
    if value in (None, ""):
        return None
    parsed = pd.to_datetime(str(value), format="%Y-%m-%d", errors="coerce")
    if pd.isna(parsed):
        warnings.append(f"Ignored '{name}': '{value}' is not a valid YYYY-MM-DD date.")
        return None
    return parsed.date()


def validate_filters(raw: dict, known_projects: list[str]) -> tuple[SearchFilters, list[str], str | None]:
    """Turn the AI's JSON into safe filters. Returns (filters, warnings, unsupported_reason)."""
    warnings: list[str] = []
    unsupported = raw.get("unsupported_reason")
    unsupported = str(unsupported).strip() if unsupported not in (None, "", False) else None

    lookup = {p.casefold(): p for p in known_projects}
    projects = []
    for name in _as_list(raw.get("projects")):
        match = lookup.get(str(name).strip().casefold())
        if match:
            if match not in projects:
                projects.append(match)
        else:
            warnings.append(f"Ignored project '{name}': it is not in the uploaded data.")

    keywords = []
    for word in _as_list(raw.get("task_keywords"))[:MAX_KEYWORDS]:
        word = str(word).strip()[:40]
        if word and word.casefold() not in {k.casefold() for k in keywords}:
            keywords.append(word)

    statuses = []
    for status in _as_list(raw.get("review_status")):
        status = str(status).strip().upper()
        if status in REVIEW_STATUSES:
            if status not in statuses:
                statuses.append(status)
        else:
            warnings.append(f"Ignored review status '{status}'. Allowed: {', '.join(REVIEW_STATUSES)}.")

    date_from = _as_date(raw.get("date_from"), "date_from", warnings)
    date_to = _as_date(raw.get("date_to"), "date_to", warnings)
    if date_from and date_to and date_from > date_to:
        warnings.append("The start date was after the end date, so the two were swapped.")
        date_from, date_to = date_to, date_from

    filters = SearchFilters(
        projects=projects,
        task_keywords=keywords,
        date_from=date_from,
        date_to=date_to,
        hours_greater_than=_as_hours(raw.get("hours_greater_than"), "hours_greater_than", warnings),
        hours_at_least=_as_hours(raw.get("hours_at_least"), "hours_at_least", warnings),
        hours_less_than=_as_hours(raw.get("hours_less_than"), "hours_less_than", warnings),
        hours_at_most=_as_hours(raw.get("hours_at_most"), "hours_at_most", warnings),
        review_status=statuses,
    )
    return filters, warnings, unsupported


def apply_filters(data: pd.DataFrame, filters: SearchFilters) -> pd.DataFrame:
    """Apply validated filters with Pandas. Rows with an unusable value are kept out of
    numeric or date filters but are still searchable by text and status."""
    mask = pd.Series(True, index=data.index)
    if filters.projects:
        mask &= data["project_clean"].isin(filters.projects)
    if filters.employees:
        wanted = {e.casefold() for e in filters.employees}
        mask &= data["employee"].str.strip().str.casefold().isin(wanted)
    if filters.entry_ids:
        wanted = {e.casefold() for e in filters.entry_ids}
        mask &= data["entry_id"].str.strip().str.casefold().isin(wanted)
    if filters.task_keywords:
        task = data["task"].str.lower()
        any_word = pd.Series(False, index=data.index)
        for word in filters.task_keywords:
            any_word |= task.str.contains(word.lower(), regex=False)
        mask &= any_word
    dates = data["date_parsed"]
    if filters.date_from:
        mask &= dates >= pd.Timestamp(filters.date_from)
    if filters.date_to:
        mask &= dates <= pd.Timestamp(filters.date_to)
    hours = data["hours_value"]
    if filters.hours_greater_than is not None:
        mask &= hours > filters.hours_greater_than
    if filters.hours_at_least is not None:
        mask &= hours >= filters.hours_at_least
    if filters.hours_less_than is not None:
        mask &= hours < filters.hours_less_than
    if filters.hours_at_most is not None:
        mask &= hours <= filters.hours_at_most
    if filters.review_status:
        mask &= data["review_status"].isin(filters.review_status)
    return result_view(data[mask.fillna(False)]).sort_values(["date", "entry_id"], kind="mergesort")


def search_context(data: pd.DataFrame, today: date | None = None) -> str:
    """The only facts about the data that the AI receives: names and ranges, no rows."""
    today = today or date.today()
    projects = sorted(p for p in data["project_clean"].unique() if p)
    dates = data["date_parsed"].dropna()
    span = (f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if not dates.empty else "unknown")
    tasks = sorted({t for t in data["task_clean"].unique() if t and t != "(no description)"})[:40]
    return "\n".join([
        "Projects (use these exact names): " + "; ".join(projects),
        f"Dates in the data: {span}. Latest entry date: {dates.max():%Y-%m-%d}." if not dates.empty
        else "Dates in the data: unknown.",
        f"Today's date: {today:%Y-%m-%d}.",
        "Review statuses: OK, SUSPICIOUS (kept in totals, needs review), INVALID (excluded from totals).",
        "Example task descriptions: " + "; ".join(tasks),
    ])


# --------------------------------------------------------------------------- #
# Rule-based interpretation (no AI)
# --------------------------------------------------------------------------- #
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], start=1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
_NUM = r"(\d+(?:\.\d+)?)"
_HOUR_RULES = [
    ("hours_at_least", rf"(?:at least|minimum of|min\.?|>=)\s*{_NUM}"),
    ("hours_at_most", rf"(?:at most|maximum of|max\.?|up to|<=)\s*{_NUM}"),
    ("hours_greater_than", rf"(?:more than|over|above|greater than|exceeding|>)\s*{_NUM}"),
    ("hours_less_than", rf"(?:less than|under|below|fewer than|<)\s*{_NUM}"),
]
_STATUS_RULES = [
    (SUSPICIOUS, r"\b(suspicious|flagged|needs? review|to review|for review)\b"),
    (INVALID, r"\b(invalid|excluded|rejected|errors?|bad rows?)\b"),
    ("OK", r"\b(ok|clean|valid)\b"),
]
_STOPWORDS = set("""a an and any all are by data day days entries entry find for from get give hour hours h hrs in is
list logged me of on or record records rows row show shows than that the this those to week weeks what which with
work worked working tasks task during between last latest recent about please time spent per each where""".split())


def _latest_week(data: pd.DataFrame) -> tuple[date, date] | None:
    dates = data["date_parsed"].dropna()
    if dates.empty:
        return None
    latest = dates.max()
    start = (latest - pd.Timedelta(days=latest.weekday())).date()
    return start, start + pd.Timedelta(days=6).to_pytimedelta()


def rule_based_filters(query: str, data: pd.DataFrame) -> tuple[SearchFilters, list[str]]:
    """Read simple phrases from the question with regular expressions. Returns (filters, notes)."""
    text = f" {query.lower()} "
    notes: list[str] = []
    filters = SearchFilters()

    masked, filters.employees, filters.entry_ids = extract_identifiers(query, data)
    text = f" {masked.lower()} ".replace("[an employee]", " ").replace("[an entry]", " ")

    projects = sorted(p for p in data["project_clean"].unique() if p)
    for project in projects:
        first = project.split()[0].lower()
        if project.lower() in text or (len(first) >= 4 and re.search(rf"\b{re.escape(first)}\b", text)):
            filters.projects.append(project)
            text = text.replace(project.lower(), " ")
            text = re.sub(rf"\b{re.escape(first)}\b", " ", text)

    for field_name, pattern in _HOUR_RULES:
        match = re.search(pattern + r"\s*(?:h|hrs|hours?)?\b", text)
        if match:
            value = float(match.group(1))
            if 0 <= value <= 24:
                setattr(filters, field_name, value)
            text = text.replace(match.group(0), " ")

    for status, pattern in _STATUS_RULES:
        if re.search(pattern, text):
            filters.review_status.append(status)
            text = re.sub(pattern, " ", text)

    if re.search(r"\b(last|latest|this|most recent) week\b", text):
        week = _latest_week(data)
        if week:
            filters.date_from, filters.date_to = week
            notes.append(f"'Last week' was read as the latest week in the data ({week[0]:%d %b} to {week[1]:%d %b %Y}).")
        text = re.sub(r"\b(last|latest|this|most recent) week( of (the )?data)?\b", " ", text)

    dates = data["date_parsed"].dropna()
    for word, month in MONTHS.items():
        if re.search(rf"\b{word}\b", text) and filters.date_from is None:
            years = sorted({d.year for d in dates if d.month == month}) or [date.today().year]
            year = years[-1]
            start = date(year, month, 1)
            end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).date()
            filters.date_from, filters.date_to = start, end
            text = re.sub(rf"\b{word}\b", " ", text)
            break

    words = [w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", text) if w not in _STOPWORDS]
    for word in words[:MAX_KEYWORDS]:
        stem = word[:-1] if word.endswith("s") and len(word) > 4 else word
        if stem not in filters.task_keywords:
            filters.task_keywords.append(stem)
    return filters, notes


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _rule_search(data: pd.DataFrame, query: str, note: str = "") -> SearchOutcome:
    filters, notes = rule_based_filters(query, data)
    if filters.is_empty():
        message = (note + " " if note else "") + "No filters were recognised, so an exact keyword search was used."
        return SearchOutcome(results=keyword_search(data, query), mode_used=MODE_KEYWORD, message=message.strip())
    return SearchOutcome(results=apply_filters(data, filters), mode_used=MODE_RULES, filters=filters,
                         warnings=notes, message=note)


def run_search(data: pd.DataFrame, query: str, mode: str, service=None, today: date | None = None) -> SearchOutcome:
    """Search the records. `service` is an AIService (or None when AI is not used)."""
    query = (query or "").strip()[:MAX_QUERY_CHARS]
    if not query:
        return SearchOutcome(results=result_view(data).iloc[0:0], mode_used=mode,
                             message="Type something to search for.")

    if mode == MODE_KEYWORD:
        return SearchOutcome(results=keyword_search(data, query), mode_used=MODE_KEYWORD)

    if is_ranking_request(query):
        return SearchOutcome(results=result_view(data).iloc[0:0], mode_used=mode, refused=True,
                             message=RANKING_REFUSAL)

    if mode == MODE_RULES:
        return _rule_search(data, query)

    fallback = "Showing rule-based results instead."
    if service is None or not getattr(service, "available", False):
        reason = getattr(service, "unavailable_reason", "") or "AI search is not available."
        return _rule_search(data, query, f"{reason} {fallback}")

    masked, employees, entry_ids = extract_identifiers(query, data)
    context = search_context(data, today)
    sent = f"Question: {masked}\n\n{context}"
    raw_text, error = service.interpret_search(masked, context)
    if error:
        outcome = _rule_search(data, query, f"AI search failed: {error} {fallback}")
        outcome.sent_to_ai = sent
        return outcome
    raw = parse_filter_json(raw_text)
    if raw is None:
        outcome = _rule_search(data, query, f"The AI did not return a usable filter. {fallback}")
        outcome.sent_to_ai = sent
        return outcome

    projects = sorted(p for p in data["project_clean"].unique() if p)
    filters, warnings, unsupported = validate_filters(raw, projects)
    if unsupported:
        return SearchOutcome(results=result_view(data).iloc[0:0], mode_used=MODE_AI, refused=True,
                             sent_to_ai=sent, model=service.model,
                             message=f"The AI could not turn this into a record search: {unsupported}")
    filters.employees = employees
    filters.entry_ids = entry_ids
    if filters.is_empty():
        outcome = _rule_search(data, query, f"The AI found no filters in this question. {fallback}")
        outcome.sent_to_ai = sent
        outcome.warnings = warnings + outcome.warnings
        return outcome
    return SearchOutcome(results=apply_filters(data, filters), mode_used=MODE_AI, filters=filters,
                         warnings=warnings, sent_to_ai=sent, model=service.model)
