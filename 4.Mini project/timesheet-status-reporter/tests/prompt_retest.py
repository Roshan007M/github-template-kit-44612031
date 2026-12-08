"""
Prompt improvement re-test: original vs improved RAG explanation prompt.

    v1 (original):  prompts/archive/rag_explanation_v1.txt
    v2 (improved):  prompts/rag_explanation.txt

The change (ONE prompt change): v2 states the fixed thresholds, forbids
recalculating or mentioning any other status, and requires a strict
"STATUS: / EXPLANATION:" output format.

The script sends both versions to Groq for every budgeted project in the sample
dataset, runs each response through the same Python guard the app uses, and
writes the results to tests/prompt_retest_results.md.

This calls the real Groq API, so it needs GROQ_API_KEY in .env or
.streamlit/secrets.toml. It is NOT part of the automated pytest suite.

Usage (from the project root):
    python tests\\prompt_retest.py            (3 runs per project and version)
    python tests\\prompt_retest.py --runs 5
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import data_processor as dp  # noqa: E402
from utils import rag_engine  # noqa: E402
from utils.ai_service import AIService  # noqa: E402
from utils.validation import validate_timesheet  # noqa: E402

VERSIONS = [
    ("v1 (original)", "archive/rag_explanation_v1.txt"),
    ("v2 (improved)", "rag_explanation.txt"),
]
OUTPUT = ROOT / "tests" / "prompt_retest_results.md"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare the original and improved RAG explanation prompts.")
    parser.add_argument("--runs", type=int, default=3, help="Runs per project and prompt version (default 3).")
    args = parser.parse_args()

    service = AIService()
    if not service.available:
        print(f"Cannot run the re-test: {service.unavailable_reason}")
        return 1

    report = validate_timesheet((ROOT / "data" / "timesheets.csv").read_bytes())
    metrics = dp.compute_project_metrics(report.data, report.project_budgets)
    budgeted = metrics[metrics["rag_status"] != rag_engine.BUDGET_REVIEW]

    summary_rows, examples, details = [], {}, []
    for label, prompt_file in VERSIONS:
        accepted = rejected = api_errors = 0
        reasons: Counter[str] = Counter()
        words = []
        for run in range(1, args.runs + 1):
            for _, row in budgeted.iterrows():
                result = service.rag_explanation_for_row(row, prompt_file=prompt_file)
                if result.source == "ai":
                    accepted += 1
                    words.append(len(result.text.split()))
                    outcome = "accepted"
                elif result.raw_ai_text:
                    rejected += 1
                    reasons[result.message.split(".")[0]] += 1
                    words.append(len(result.raw_ai_text.split()))
                    outcome = "rejected: " + result.message
                else:
                    api_errors += 1
                    outcome = "API error: " + result.message
                details.append((label, run, row["project"], row["rag_status"], outcome))
                if row["project"] == budgeted.iloc[0]["project"] and label not in examples:
                    examples[label] = result.raw_ai_text or result.text
                print(f"{label} run {run} {row['project']}: {outcome[:100]}")
        answered = accepted + rejected
        summary_rows.append({
            "version": label,
            "attempts": accepted + rejected + api_errors,
            "accepted": accepted,
            "rejected": rejected,
            "api_errors": api_errors,
            "acceptance": f"{accepted / answered * 100:.0f}%" if answered else "n/a",
            "avg_words": f"{sum(words) / len(words):.0f}" if words else "n/a",
            "reasons": "; ".join(f"{r} (x{n})" for r, n in reasons.most_common()) or "-",
        })

    lines = [
        "# Prompt re-test results",
        "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Model: `{service.model}`",
        f"- Projects: {len(budgeted)} budgeted projects from data/timesheets.csv, {args.runs} run(s) each",
        "- Guard: the same Python validation the app uses (status must match, no invented % or hours)",
        "",
        "| Prompt | Attempts | Accepted | Rejected by guard | API errors | Acceptance rate | Avg words | Rejection reasons |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        lines.append(f"| {r['version']} | {r['attempts']} | {r['accepted']} | {r['rejected']} | {r['api_errors']} | "
                     f"{r['acceptance']} | {r['avg_words']} | {r['reasons']} |")
    lines += ["", f"## Example output for {budgeted.iloc[0]['project']}", ""]
    for label, text in examples.items():
        lines += [f"**{label}**", "", "```text", text.strip(), "```", ""]
    lines += ["## Every attempt", "", "| Prompt | Run | Project | Python status | Outcome |", "|---|---|---|---|---|"]
    for label, run, project, status, outcome in details:
        lines.append(f"| {label} | {run} | {project} | {status} | {outcome.replace('|', '/')[:160]} |")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults written to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
