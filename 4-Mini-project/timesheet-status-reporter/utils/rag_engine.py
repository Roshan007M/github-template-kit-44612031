"""
Rule-based RAG (Red / Amber / Green) status and guards for AI-generated text.

The RAG status is decided ONLY here, by fixed thresholds:
    GREEN  budget used  <  80%
    AMBER  budget used  80% to 100% (both inclusive)
    RED    budget used  > 100%
Projects with a budget of 0 hours (or no usable budget) get BUDGET REVIEW,
because a utilisation percentage cannot be calculated for them.

Thresholds are applied to the percentage rounded to 2 decimal places, which is
exactly the figure shown in the app, so the status always matches the display.

The AI never decides a status. Every AI text is checked by the functions below;
if it states a status different from the Python status, it is rejected and a
Python-generated fallback is shown instead.
"""

from __future__ import annotations

import math
import re

GREEN = "GREEN"
AMBER = "AMBER"
RED = "RED"
BUDGET_REVIEW = "BUDGET REVIEW"
RAG_STATUSES = [GREEN, AMBER, RED]

GREEN_LIMIT = 80.0  # below this -> GREEN
AMBER_LIMIT = 100.0  # up to and including this -> AMBER, above -> RED

STATUS_ORDER = {GREEN: 0, BUDGET_REVIEW: 1, AMBER: 2, RED: 3}

# Status palette: colour is always paired with an icon and a text label.
STATUS_COLORS = {
    GREEN: "#0aac23",
    AMBER: "#fbb315",
    RED: "#dc3c3d",
    BUDGET_REVIEW: "#8a8a8a",
}
STATUS_ICONS = {GREEN: "🟢", AMBER: "🟠", RED: "🔴", BUDGET_REVIEW: "⚪"}

_STATUS_WORD = re.compile(r"\b(red|amber|green|yellow)\b", re.IGNORECASE)
_PERCENT = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*%")
_OVERALL = re.compile(r"overall(?:\s+portfolio)?(?:\s+(?:project\s+)?status)?\s*(?:is|:|-|=)?\s*\(?\s*(red|amber|green|yellow)\b",
                      re.IGNORECASE)
_RULE_LINE = re.compile(r"\b80\b.*\b100\b|\b100\b.*\b80\b")
_HOURS = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:hours|hour|hrs|hr|h)\b", re.IGNORECASE)
_EMPLOYEE_ID = re.compile(r"\bEMP-\d+\b", re.IGNORECASE)
NUMBER_TOLERANCE = 0.5


def status_label(status: str) -> str:
    """Icon + text, so status is never shown by colour alone."""
    return f"{STATUS_ICONS.get(status, '')} {status}".strip()


def budget_used_pct(total_hours: float, budget_hours: float) -> float:
    """Budget Used % = (Total Hours Logged / Budget Hours) x 100, rounded to 2 dp.
    Returns NaN when the budget is zero, negative or missing (never divides by zero)."""
    if budget_hours is None or _is_nan(budget_hours) or budget_hours <= 0:
        return math.nan
    return round(float(total_hours) / float(budget_hours) * 100.0, 2)


def determine_rag(utilization_pct: float, budget_hours: float) -> str:
    """Return GREEN / AMBER / RED, or BUDGET REVIEW when no valid budget exists."""
    if budget_hours is None or _is_nan(budget_hours) or budget_hours <= 0:
        return BUDGET_REVIEW
    if utilization_pct is None or _is_nan(utilization_pct):
        return BUDGET_REVIEW
    pct = round(float(utilization_pct), 2)
    if pct < GREEN_LIMIT:
        return GREEN
    if pct <= AMBER_LIMIT:
        return AMBER
    return RED


def overall_status(statuses: list[str]) -> str:
    """Portfolio status = the most severe RAG status among budgeted projects."""
    rag_only = [s for s in statuses if s in RAG_STATUSES]
    if not rag_only:
        return BUDGET_REVIEW
    return max(rag_only, key=lambda s: STATUS_ORDER[s])


def python_explanation(project: str, total_hours: float, budget_hours: float,
                       utilization_pct: float, status: str) -> str:
    """Deterministic explanation used when AI is unavailable or rejected."""
    if status == BUDGET_REVIEW:
        return (
            f"{project} has {total_hours:,.1f} hours logged but a budget of {budget_hours:g} hours. "
            "A budget utilisation percentage cannot be calculated without a budget, so no Red/Amber/Green "
            "status is assigned. The project needs a budget review: please confirm the approved budget hours."
        )
    remaining = budget_hours - total_hours
    base = (
        f"{project} has used {total_hours:,.1f} of {budget_hours:,.1f} budgeted hours "
        f"({utilization_pct:.2f}% of budget). "
    )
    if status == GREEN:
        return base + (
            f"This is below the 80% threshold, so the status is GREEN. "
            f"{remaining:,.1f} hours remain in the budget."
        )
    if status == AMBER:
        return base + (
            "This is between 80% and 100% of the budget, so the status is AMBER. "
            f"Only {remaining:,.1f} hours remain, so effort should be monitored closely."
        )
    return base + (
        f"This is above 100% of the budget, so the status is RED. "
        f"The project is {abs(remaining):,.1f} hours over budget and needs corrective action."
    )


# --------------------------------------------------------------------------- #
# Guards for AI output
# --------------------------------------------------------------------------- #
def _is_nan(value) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def _strip_names(text: str, names: list[str]) -> str:
    """Remove project names so a name like 'Redwood' or 'Project Red' is not read as a status."""
    for name in sorted(names, key=len, reverse=True):
        if name:
            text = re.sub(re.escape(name), " ", text, flags=re.IGNORECASE)
    return text


def find_status_mentions(text: str, project_names: list[str] | None = None) -> set[str]:
    """Return the set of RAG statuses mentioned in the text (yellow is read as AMBER)."""
    cleaned = _strip_names(text or "", project_names or [])
    found = set()
    for word in _STATUS_WORD.findall(cleaned):
        word = word.upper()
        found.add(AMBER if word == "YELLOW" else word)
    return found


def _numbers_ok(found: list[float], allowed: list[float]) -> list[float]:
    """Return numbers in `found` that are not within tolerance of any allowed value."""
    bad = []
    for value in found:
        if not any(abs(value - a) <= NUMBER_TOLERANCE for a in allowed if not _is_nan(a)):
            bad.append(value)
    return bad


def check_text_status(text: str, expected_status: str, project_names: list[str] | None = None) -> tuple[bool, str]:
    """Generic check for any AI text about ONE project (summary or explanation)."""
    if text is None or not str(text).strip():
        return False, "The AI returned an empty response."
    mentioned = find_status_mentions(text, project_names)
    if expected_status == BUDGET_REVIEW:
        if mentioned:
            return False, (f"The AI assigned a colour status ({', '.join(sorted(mentioned))}) to a zero-budget "
                           "project. Zero-budget projects must not receive a Red/Amber/Green status.")
        return True, ""
    wrong = mentioned - {expected_status}
    if wrong:
        return False, (f"The AI text mentions status {', '.join(sorted(wrong))}, but the Python-calculated "
                       f"status is {expected_status}. The AI text was rejected.")
    return True, ""


def validate_rag_explanation(text: str, expected_status: str, project_name: str,
                             allowed_percentages: list[float], allowed_hours: list[float]) -> tuple[bool, str, str]:
    """Validate the RAG explanation. Returns (ok, reason, cleaned_explanation).

    Accepts either the structured format
        STATUS: <status>
        EXPLANATION: <text>
    or plain text. In both cases the text must not mention any other status and
    must not contain percentages or hour figures that Python did not calculate.
    """
    if text is None or not str(text).strip():
        return False, "The AI returned an empty response.", ""
    raw = str(text).strip()

    declared = None
    status_line = re.search(r"^\s*\**\s*STATUS\s*\**\s*:\s*\**\s*([A-Za-z ]+?)\s*\**\s*$", raw,
                            flags=re.IGNORECASE | re.MULTILINE)
    if status_line:
        declared = status_line.group(1).strip().upper()
        if declared == "YELLOW":
            declared = AMBER
        expected_declared = "BUDGET REVIEW" if expected_status == BUDGET_REVIEW else expected_status
        if declared != expected_declared:
            return False, (f"The AI declared status '{declared}', but the Python-calculated status is "
                           f"{expected_status}. The AI text was rejected."), ""

    explanation = raw
    exp_match = re.search(r"EXPLANATION\s*\**\s*:\s*(.*)", raw, flags=re.IGNORECASE | re.DOTALL)
    if exp_match:
        explanation = exp_match.group(1).strip()
    elif status_line:
        explanation = (raw[:status_line.start()] + raw[status_line.end():]).strip()
    explanation = explanation.strip("* \n")
    if len(explanation) < 20:
        return False, "The AI response was too short or malformed to use.", ""

    ok, reason = check_text_status(explanation, expected_status, [project_name])
    if not ok:
        return False, reason, ""

    percents = [float(p.replace(",", ".")) for p in _PERCENT.findall(explanation)]
    bad_pct = _numbers_ok(percents, allowed_percentages)
    if bad_pct:
        return False, (f"The AI stated percentage(s) {', '.join(f'{p:g}%' for p in bad_pct)} that were not "
                       "calculated by Python. The AI text was rejected."), ""
    hours = [float(h) for h in _HOURS.findall(explanation)]
    bad_hours = _numbers_ok(hours, allowed_hours)
    if bad_hours:
        return False, (f"The AI stated hour figure(s) {', '.join(f'{h:g}' for h in bad_hours)} that were not "
                       "calculated by Python. The AI text was rejected."), ""
    if _EMPLOYEE_ID.search(explanation):
        return False, "The AI text contains an employee identifier, which is not allowed.", ""
    return True, "", explanation


def validate_summary(text: str, expected_status: str, project_name: str,
                     allowed_hours: list[float], max_chars: int = 900) -> tuple[bool, str, str]:
    """Validate an AI work summary. Returns (ok, reason, cleaned_text)."""
    if text is None or not str(text).strip():
        return False, "The AI returned an empty response.", ""
    cleaned = str(text).strip().strip('"').strip()
    if len(cleaned) < 20:
        return False, "The AI response was too short to be a useful summary.", ""
    if len(cleaned) > max_chars:
        return False, "The AI response was much longer than requested and was not used.", ""
    ok, reason = check_text_status(cleaned, expected_status, [project_name])
    if not ok:
        return False, reason, ""
    if _PERCENT.search(cleaned):
        return False, "The AI summary contains a percentage that Python did not provide.", ""
    bad_hours = _numbers_ok([float(h) for h in _HOURS.findall(cleaned)], allowed_hours)
    if bad_hours:
        return False, (f"The AI summary states hour figure(s) {', '.join(f'{h:g}' for h in bad_hours)} "
                       "that were not provided by Python."), ""
    if _EMPLOYEE_ID.search(cleaned):
        return False, "The AI text contains an employee identifier, which is not allowed.", ""
    return True, "", cleaned


def validate_email(text: str, project_status: dict[str, str], overall: str,
                   allowed_percentages: list[float]) -> tuple[bool, list[str]]:
    """Validate an AI-generated stakeholder email. Returns (ok, list_of_problems)."""
    problems: list[str] = []
    if text is None or not str(text).strip():
        return False, ["The AI returned an empty email."]
    body = str(text).strip()
    lines = body.splitlines()
    first = next((ln.strip() for ln in lines if ln.strip()), "")
    if not re.match(r"^\**\s*subject\s*\**\s*:", first, flags=re.IGNORECASE):
        problems.append("The email does not start with a 'Subject:' line.")
    if len(body) < 300:
        problems.append("The email is too short to be a complete status report.")

    names = list(project_status)
    lowered = body.lower()
    for name in names:
        if name.lower() not in lowered:
            problems.append(f"The email does not mention project '{name}'.")

    existing = {s for s in project_status.values() if s in RAG_STATUSES}
    if overall in RAG_STATUSES:
        existing.add(overall)

    # 1. Any explicit "overall status" statement must match the Python overall status.
    for match in _OVERALL.finditer(body):
        word = match.group(1).upper()
        word = AMBER if word == "YELLOW" else word
        if word != overall:
            problems.append(f"The email states an overall status of {word}, but the Python overall status is {overall}.")

    # 2. Line-by-line check. A heading that names one project opens a block; the block
    #    ends at a blank line or the next heading. Statuses inside a block must match.
    current: str | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            current = None
            continue
        low = stripped.lower()
        mentioned = [n for n in names if n.lower() in low]
        is_list_item = bool(re.match(r"^([-*\u2022]|\d+[.)])\s", stripped))
        looks_like_heading = stripped.startswith("#") or bool(re.match(r"^\*\*[^*]+\*\*:?$", stripped)) or (
            len(stripped) < 80 and not is_list_item and not stripped.endswith(".")
            and not low.startswith(("subject", "reporting period", "hello", "regards")))
        if looks_like_heading:
            current = mentioned[0] if len(mentioned) == 1 else None

        found = find_status_mentions(_OVERALL.sub(" ", stripped), names)
        if not found:
            continue
        if len(mentioned) == 1:
            allowed = {project_status[mentioned[0]]}
        elif len(mentioned) > 1:
            allowed = {project_status[n] for n in mentioned}
        elif current is not None:
            allowed = {project_status[current]}
        elif _RULE_LINE.search(stripped):
            allowed = set(RAG_STATUSES)  # a line explaining the threshold rules
        else:
            allowed = existing
        wrong = found - allowed
        if wrong:
            problems.append(
                f"Status mismatch in line \"{stripped[:90]}\": found {', '.join(sorted(wrong))}, "
                f"expected {', '.join(sorted(a for a in allowed if a in RAG_STATUSES)) or 'no colour status'}."
            )

    percents = [float(p.replace(",", ".")) for p in _PERCENT.findall(body)]
    bad_pct = _numbers_ok(percents, allowed_percentages)
    if bad_pct:
        problems.append("The email contains percentage(s) not calculated by Python: "
                        + ", ".join(f"{p:g}%" for p in sorted(set(bad_pct))) + ".")
    if _EMPLOYEE_ID.search(body):
        problems.append("The email contains an employee identifier, which is not allowed.")
    return (not problems), problems


# --------------------------------------------------------------------------- #
# In-app self checks (shown on the Data Quality and Testing page)
# --------------------------------------------------------------------------- #
def self_check_cases() -> list[dict]:
    """Run quick deterministic checks of the RAG rules and AI guards."""
    cases = []

    def add(name: str, expected, actual) -> None:
        cases.append({"check": name, "expected": str(expected), "actual": str(actual),
                      "result": "PASS" if expected == actual else "FAIL"})

    add("79.99% of budget", GREEN, determine_rag(79.99, 100))
    add("Exactly 80% of budget", AMBER, determine_rag(80.0, 100))
    add("Exactly 100% of budget", AMBER, determine_rag(100.0, 100))
    add("100.01% of budget", RED, determine_rag(100.01, 100))
    add("Zero budget (no division)", BUDGET_REVIEW, determine_rag(budget_used_pct(50, 0), 0))
    add("208 of 260 hours (float edge) -> 80%", AMBER, determine_rag(budget_used_pct(208, 260), 260))
    ok, _, _ = validate_rag_explanation(
        "STATUS: GREEN\nEXPLANATION: The project is fine and well within budget.", RED,
        "Demo Project", [120.0, 80.0, 100.0], [240.0, 200.0, 40.0])
    add("AI says GREEN for a RED project -> rejected", False, ok)
    ok, _, _ = validate_rag_explanation(
        "STATUS: RED\nEXPLANATION: Demo Project has used 120% of its budget, which is above the 100% limit.",
        RED, "Demo Project", [120.0, 80.0, 100.0], [240.0, 200.0, 40.0])
    add("AI agrees with RED -> accepted", True, ok)
    ok, _, _ = validate_rag_explanation(
        "STATUS: RED\nEXPLANATION: Demo Project has used 135% of its budget.", RED,
        "Demo Project", [120.0, 80.0, 100.0], [240.0, 200.0, 40.0])
    add("AI invents a percentage -> rejected", False, ok)
    ok, _ = check_text_status("", GREEN)
    add("Empty AI response -> rejected", False, ok)
    return cases
