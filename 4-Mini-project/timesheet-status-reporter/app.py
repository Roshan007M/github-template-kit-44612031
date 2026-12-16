"""
AI-59 Project Timesheet Status Reporter - Streamlit entry point.

Run locally (Windows PowerShell or Command Prompt, from the project folder):
    python -m streamlit run app.py

All numbers and RAG statuses are computed with Pandas and fixed Python rules.
The Groq model only writes text (summaries, explanations, email) and every AI
response is checked before it is shown.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import data_processor as dp
from utils import rag_engine
from utils import search_engine as se
from utils.ai_service import AIResult, AIService, get_api_key, get_model_name
from utils.validation import (
    INVALID,
    REQUIRED_COLUMNS,
    SUSPICIOUS,
    WARNING,
    read_csv_bytes,
    reviewed_dataset,
    validate_timesheet,
)

APP_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = APP_DIR / "data" / "timesheets.csv"

PAGES = [
    "Dashboard",
    "Timesheet Upload",
    "Search Records",
    "Project Analytics",
    "AI Project Reports",
    "Weekly Status Email",
    "Data Quality & Testing",
]
PAGE_ICONS = {
    "Dashboard": "📊",
    "Timesheet Upload": "📤",
    "Search Records": "🔍",
    "Project Analytics": "📈",
    "AI Project Reports": "🤖",
    "Weekly Status Email": "✉️",
    "Data Quality & Testing": "🧪",
}

# Categorical palette in a fixed order (colour follows the project, never its rank)
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9e9e9e"
SINGLE_SERIES = "#257de0"
GRID = "#ececec"
TEXT_SECONDARY = "#666666"

RESPONSIBLE_AI_NOTE = (
    "Responsible AI: figures and RAG statuses are calculated by Python, not by AI. Flags are prompts for human "
    "review, not judgements about any employee. No employee ranking or productivity scoring is performed."
)

st.set_page_config(page_title="Timesheet Status Reporter", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: #f7f9fc;
        border: 1px solid #e3e8ef;
        border-radius: 12px;
        padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] p { font-weight: 600; color: #4a5568; }
    [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
    [data-testid="stMetricLabel"] p {
        white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    }
    .rag-badge {
        display: inline-block; padding: 2px 12px; border-radius: 999px;
        font-weight: 700; font-size: 0.85rem; color: #191919; border: 1.5px solid;
    }
    .source-tag { font-size: 0.8rem; color: #555; }
    .block-container { padding-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# State and cached analysis
# --------------------------------------------------------------------------- #
def load_sample_bytes() -> bytes:
    try:
        return SAMPLE_PATH.read_bytes()
    except OSError:
        return b""


def init_state() -> None:
    if "raw_bytes" not in st.session_state:
        st.session_state.raw_bytes = load_sample_bytes()
        st.session_state.source_name = "Sample dataset (data/timesheets.csv)"
        st.session_state.is_sample = True
    st.session_state.setdefault("ai_reports", {})
    st.session_state.setdefault("emails", {})
    st.session_state.setdefault("upload_sig", None)
    st.session_state.setdefault("search_cache", {})


@st.cache_data(show_spinner=False)
def analyse(raw: bytes) -> dict:
    """Validate and analyse the CSV bytes. Cached per file content."""
    report = validate_timesheet(raw)
    bundle = {"report": report}
    if report.ok:
        metrics = dp.compute_project_metrics(report.data, report.project_budgets)
        bundle.update(
            metrics=metrics,
            kpis=dp.compute_kpis(metrics, report.data),
            weekly=dp.weekly_effort(report.data),
            tasks=dp.task_breakdown(report.data),
            weeks=dp.available_weeks(report.data),
        )
    return bundle


@st.cache_resource(show_spinner=False)
def _cached_service(key_fingerprint: str, model: str, _api_key: str | None) -> AIService:
    return AIService(api_key=_api_key or "", model=model, read_settings=False)


def get_service() -> AIService:
    key = get_api_key()
    model = get_model_name()
    fingerprint = hashlib.sha256((key or "").encode("utf-8")).hexdigest()[:12]
    return _cached_service(fingerprint, model, key)


def dataset_key() -> str:
    return hashlib.sha256(st.session_state.raw_bytes).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #
def badge(status: str) -> str:
    color = rag_engine.STATUS_COLORS.get(status, NEUTRAL)
    return (f'<span class="rag-badge" style="background:{color}26;border-color:{color}">'
            f'{rag_engine.status_label(status)}</span>')


def fmt_pct(value) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.2f}%"


def fmt_hours(value) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:,.1f}"


def source_caption(result: AIResult) -> None:
    if result.source == "ai":
        st.markdown(f'<span class="source-tag">🤖 AI-generated with Groq · model <code>{result.model}</code> · '
                    "checked by Python guard</span>", unsafe_allow_html=True)
    elif result.source == "python":
        st.markdown('<span class="source-tag">🧮 Python-generated (AI not used for this item)</span>',
                    unsafe_allow_html=True)
        if result.message:
            st.caption(result.message)
    else:
        st.markdown('<span class="source-tag">🧮 Python fallback (AI output not used)</span>',
                    unsafe_allow_html=True)
        if result.message:
            st.caption(f"Reason: {result.message}")
        if result.raw_ai_text:
            with st.expander("Show the rejected AI output"):
                st.text(result.raw_ai_text)


def metrics_display(metrics: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Project": metrics["project"],
        "Status": metrics["rag_status"].map(rag_engine.status_label),
        "Hours logged": metrics["total_hours"],
        "Budget hours": metrics["budget_hours"],
        "Budget used %": metrics["budget_used_pct"],
        "Remaining hours": metrics["remaining_hours"],
        "Entries": metrics["entries"],
        "Avg hours / entry": metrics["avg_hours_per_entry"],
        "Entries > 12 h": metrics["entries_over_12h"],
        "Flagged hours": metrics["flagged_hours"],
        "Note": metrics["budget_note"],
    })
    return out


METRIC_COLUMN_CONFIG = {
    "Hours logged": st.column_config.NumberColumn(format="%.1f"),
    "Budget hours": st.column_config.NumberColumn(format="%.1f"),
    "Budget used %": st.column_config.NumberColumn(format="%.2f%%", help="(Total hours / Budget hours) x 100. "
                                                   "Empty for zero-budget projects."),
    "Remaining hours": st.column_config.NumberColumn(format="%.1f", help="Budget hours - Total hours. "
                                                     "Negative means over budget. Empty for zero budget."),
    "Avg hours / entry": st.column_config.NumberColumn(format="%.2f"),
    "Flagged hours": st.column_config.NumberColumn(format="%.1f", help="Hours in suspicious entries that are "
                                                   "included in the totals pending review."),
}


def style_figure(fig: go.Figure, height: int = 380, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=30, t=30, b=10),
        font=dict(family="sans-serif", size=13, color="#191919"),
        showlegend=legend,
        barcornerradius=4,
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT_SECONDARY))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT_SECONDARY))
    return fig


def project_colors(metrics: pd.DataFrame) -> dict[str, str]:
    """Fixed colour per project (alphabetical order). Projects beyond 8 share a neutral colour."""
    projects = sorted(metrics["project"].tolist())
    return {p: (CATEGORICAL[i] if i < len(CATEGORICAL) else NEUTRAL) for i, p in enumerate(projects)}


def utilization_chart(metrics: pd.DataFrame) -> go.Figure | None:
    df = metrics[metrics["rag_status"] != rag_engine.BUDGET_REVIEW].sort_values("budget_used_pct")
    if df.empty:
        return None
    labels = [f"{p}  ·  {rag_engine.status_label(s)}" for p, s in zip(df["project"], df["rag_status"])]
    fig = go.Figure(go.Bar(
        x=df["budget_used_pct"],
        y=labels,
        orientation="h",
        marker_color=[rag_engine.STATUS_COLORS[s] for s in df["rag_status"]],
        text=[f"{p:.2f}%" for p in df["budget_used_pct"]],
        textposition="inside",
        insidetextanchor="end",
        textfont=dict(color="#191919", size=13),
        customdata=df[["total_hours", "budget_hours", "rag_status", "project"]].values,
        hovertemplate="<b>%{customdata[3]}</b><br>Budget used: %{x:.2f}%<br>Hours: %{customdata[0]:,.1f} of "
                      "%{customdata[1]:,.1f}<br>Status: %{customdata[2]}<extra></extra>",
        width=0.55,
    ))
    for x, dash, label, anchor in [(80, "dot", "80%", "right"), (100, "dash", "100%", "left")]:
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", layer="below",
                      line=dict(color="#888", width=1.5, dash=dash))
        fig.add_annotation(x=x, y=1.0, yref="paper", text=label, showarrow=False, yanchor="bottom",
                           xanchor=anchor, font=dict(size=11, color=TEXT_SECONDARY))
    top = max(df["budget_used_pct"].max(), 100) * 1.1
    fig.update_xaxes(range=[0, top], title_text="Budget used (%)")
    fig.update_yaxes(title_text="")
    fig = style_figure(fig, height=max(280, 52 * len(df) + 100))
    fig.update_layout(margin=dict(l=10, r=20, t=40, b=10))
    return fig


def effort_chart(metrics: pd.DataFrame) -> go.Figure:
    df = metrics.sort_values("total_hours")
    fig = go.Figure(go.Bar(
        x=df["total_hours"], y=df["project"], orientation="h", marker_color=SINGLE_SERIES, width=0.5,
        text=[f"{h:,.1f} h" for h in df["total_hours"]], textposition="outside", cliponaxis=False,
        customdata=df[["entries", "avg_hours_per_entry"]].values,
        hovertemplate="<b>%{y}</b><br>Total hours: %{x:,.1f}<br>Entries: %{customdata[0]}<br>"
                      "Avg hours per entry: %{customdata[1]:.2f}<extra></extra>",
    ))
    fig.update_xaxes(title_text="Hours logged", range=[0, df["total_hours"].max() * 1.2])
    return style_figure(fig, height=max(260, 55 * len(df) + 80))


def budget_vs_actual_chart(metrics: pd.DataFrame) -> go.Figure:
    df = metrics.sort_values("project", ascending=False)
    fig = go.Figure()
    fig.add_bar(name="Budget hours", y=df["project"], x=df["budget_hours"], orientation="h",
                marker_color="#c9ced6", hovertemplate="<b>%{y}</b><br>Budget: %{x:,.1f} h<extra></extra>")
    fig.add_bar(name="Hours logged", y=df["project"], x=df["total_hours"], orientation="h",
                marker_color=SINGLE_SERIES, hovertemplate="<b>%{y}</b><br>Logged: %{x:,.1f} h<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.1, legend_traceorder="reversed")
    fig.update_xaxes(title_text="Hours")
    return style_figure(fig, height=max(300, 60 * len(df) + 100), legend=True)


def remaining_chart(metrics: pd.DataFrame) -> go.Figure | None:
    df = metrics[metrics["rag_status"] != rag_engine.BUDGET_REVIEW].sort_values("remaining_hours")
    if df.empty:
        return None
    fig = go.Figure(go.Bar(
        x=df["remaining_hours"], y=df["project"], orientation="h", width=0.5,
        marker_color=[rag_engine.STATUS_COLORS[s] for s in df["rag_status"]],
        text=[f"{r:,.1f} h" for r in df["remaining_hours"]], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Remaining: %{x:,.1f} hours<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#555", line_width=1)
    span = max(abs(df["remaining_hours"].min()), abs(df["remaining_hours"].max()), 1.0) * 1.3
    left = min(df["remaining_hours"].min(), 0.0) - 0.25 * span
    fig.update_xaxes(title_text="Remaining budget hours (negative = over budget)",
                     range=[left, span + 0.05 * span])
    return style_figure(fig, height=max(260, 55 * len(df) + 80))


def weekly_chart(weekly: pd.DataFrame, colors: dict[str, str], selected: list[str]) -> go.Figure:
    df = weekly[weekly["project"].isin(selected)].copy()
    week_order = df.sort_values("week_start")["week_label"].unique().tolist()
    fig = px.bar(
        df, x="week_label", y="hours", color="project", color_discrete_map=colors,
        category_orders={"week_label": week_order, "project": sorted(selected)},
        custom_data=["project", "entries"],
    )
    fig.update_traces(
        marker_line_color="white", marker_line_width=2,
        hovertemplate="<b>%{customdata[0]}</b><br>%{x}<br>Hours: %{y:,.1f}<br>Entries: %{customdata[1]}"
                      "<extra></extra>",
    )
    fig.update_layout(barmode="stack", bargap=0.45)
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="Hours logged")
    return style_figure(fig, height=420, legend=True)


def show_blocking_errors(report) -> None:
    for err in report.errors:
        st.error(err)
    st.info("Go to **Timesheet Upload** to upload a corrected file, or switch back to the sample dataset.")


# --------------------------------------------------------------------------- #
# Page 1: Dashboard
# --------------------------------------------------------------------------- #
def page_dashboard(bundle: dict) -> None:
    st.title("📊 Project Dashboard")
    report = bundle["report"]
    if not report.ok:
        show_blocking_errors(report)
        return
    metrics, k = bundle["metrics"], bundle["kpis"]
    data = report.data
    included = data[data["include_in_calculations"]]
    st.caption(f"Source: {st.session_state.source_name} · Period: "
               f"{dp.fmt_date(included['date_parsed'].min())} to {dp.fmt_date(included['date_parsed'].max())} · "
               f"{report.included_rows} of {report.total_rows} rows used in calculations")

    c = st.columns(5)
    c[0].metric("Total Projects", k["total_projects"])
    c[1].metric("Total Hours Logged", f"{k['total_hours']:,.1f}")
    zero_note = (f" Excludes {k['zero_budget_projects']} zero-budget project(s)."
                 if k["zero_budget_projects"] else "")
    c[2].metric("Average Budget Utilization", fmt_pct(k["avg_utilization"]),
                help="Mean of Budget Used % across projects with a budget above 0." + zero_note)
    c[3].metric("Projects Over Budget", k["projects_over_budget"], help="Projects with status RED (above 100%).")
    c[4].metric("Suspicious Entries", k["suspicious_entries"],
                help=f"Rows flagged for review: {k['suspicious_only']} suspicious (kept in totals) and "
                     f"{k['invalid_entries']} invalid (excluded from totals).")

    counts = k["status_counts"]
    st.markdown(
        " &nbsp; ".join(f"{badge(s)} &nbsp;{counts.get(s, 0)}" for s in
                        [rag_engine.RED, rag_engine.AMBER, rag_engine.GREEN, rag_engine.BUDGET_REVIEW]),
        unsafe_allow_html=True,
    )
    st.write("")

    st.subheader("Budget utilization")
    fig = utilization_chart(metrics)
    if fig is not None:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    else:
        st.info("No project has a budget above 0 hours, so utilization cannot be charted.")
    st.caption("GREEN below 80% · AMBER 80% to 100% · RED above 100%. Statuses are set by Python rules, "
               "never by AI.")

    st.subheader("Project status")
    table = metrics_display(metrics)[["Project", "Status", "Hours logged", "Budget hours",
                                      "Budget used %", "Remaining hours", "Note"]]
    st.dataframe(table, hide_index=True, width="stretch", column_config=METRIC_COLUMN_CONFIG, placeholder="—")

    zero = metrics[metrics["rag_status"] == rag_engine.BUDGET_REVIEW]
    for _, row in zero.iterrows():
        st.warning(f"⚪ **{row['project']}** has a budget of 0 hours with {row['total_hours']:,.1f} hours logged. "
                   "Budget used % cannot be calculated (no division by zero), so it is marked **BUDGET REVIEW** "
                   "instead of Red/Amber/Green. Please confirm the approved budget.")
    if k["suspicious_entries"]:
        st.info(f"🔎 {k['suspicious_entries']} timesheet entr{'y needs' if k['suspicious_entries'] == 1 else 'ies need'} "
                "review. See **Data Quality & Testing** for details. Nothing has been deleted.")


# --------------------------------------------------------------------------- #
# Page 2: Upload
# --------------------------------------------------------------------------- #
def template_csv() -> bytes:
    example = pd.DataFrame([
        ["TS-0001", "EMP-001", "Example Project", "Requirements workshop", "2026-11-02", 6.5, 120],
        ["TS-0002", "EMP-002", "Example Project", "API development", "2026-11-02", 7.0, 120],
    ], columns=REQUIRED_COLUMNS)
    return example.to_csv(index=False).encode("utf-8")


def page_upload(bundle: dict) -> None:
    st.title("📤 Timesheet Upload")
    st.write("Upload a timesheet CSV. Required columns: " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS) + ".")

    col_up, col_actions = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader("Upload timesheets CSV", type=["csv"], key="uploader")
    with col_actions:
        st.write("")
        if st.button("Use sample dataset", width="stretch"):
            st.session_state.raw_bytes = load_sample_bytes()
            st.session_state.source_name = "Sample dataset (data/timesheets.csv)"
            st.session_state.is_sample = True
            st.rerun()
        st.download_button("Download CSV template", template_csv(), file_name="timesheet_template.csv",
                           mime="text/csv", width="stretch")

    if uploaded is not None:
        content = uploaded.getvalue()
        sig = (uploaded.name, len(content), getattr(uploaded, "file_id", None))
        if st.session_state.upload_sig != sig:
            st.session_state.upload_sig = sig
            st.session_state.raw_bytes = content
            st.session_state.source_name = uploaded.name
            st.session_state.is_sample = False
            st.rerun()

    report = bundle["report"]
    st.subheader("Validation results")
    st.caption(f"Current file: {st.session_state.source_name}")
    if report.errors:
        for err in report.errors:
            st.error(err)
    else:
        st.success(f"File accepted: {report.total_rows} rows read, {report.included_rows} used in calculations.")

    if report.data is not None:
        c = st.columns(4)
        c[0].metric("Rows in file", report.total_rows)
        c[1].metric("Used in calculations", report.included_rows)
        c[2].metric("Suspicious (kept)", report.suspicious_rows)
        c[3].metric("Invalid (excluded)", report.invalid_rows)

    if report.warnings:
        st.subheader("Data quality warnings")
        for w in report.warnings:
            st.warning(w)

    st.subheader("Dataset preview")
    if report.data is not None:
        preview = report.data[REQUIRED_COLUMNS + ["review_status", "review_notes"]]
        st.dataframe(preview, hide_index=True, width="stretch", height=380)
        st.download_button(
            "Download reviewed dataset (all rows kept, with review flags)",
            reviewed_dataset(report.data).to_csv(index=False).encode("utf-8"),
            file_name="reviewed_timesheets.csv", mime="text/csv",
        )
        st.caption("The reviewed dataset keeps every original row and value unchanged and adds "
                   "review_status, include_in_calculations and review_notes columns.")
    else:
        raw_df, _ = read_csv_bytes(st.session_state.raw_bytes)
        if raw_df is not None and len(raw_df.columns) > 0:
            st.dataframe(raw_df.head(50), hide_index=True, width="stretch")
            st.caption("Raw preview of the uploaded file (first 50 rows). Fix the errors above to continue.")
        else:
            st.info("Nothing to preview.")

    with st.expander("Expected file format and validation rules"):
        st.markdown(
            "- `date` in **YYYY-MM-DD** format (DD-MM-YYYY is accepted with a warning).\n"
            "- `hours` and `budget_hours` must be numbers of zero or more; `budget_hours` is the total budget "
            "of the project and should be the same on every row of that project.\n"
            "- **Invalid** rows (blank key fields, invalid dates, negative or non-numeric hours, more than 24 hours, "
            "exact duplicate rows) are excluded from totals and listed for review.\n"
            "- **Suspicious** rows (more than 12 hours, 24-hour entries, daily totals above 12 hours, reused entry "
            "IDs, future dates) are kept in totals and flagged for review.\n"
            "- Zero-budget projects are marked **BUDGET REVIEW** instead of Red/Amber/Green."
        )


# --------------------------------------------------------------------------- #
# Search Records page
# --------------------------------------------------------------------------- #
SEARCH_MODES = {"AI search (Groq)": se.MODE_AI, "Rule-based search (no AI)": se.MODE_RULES,
                "Exact keywords": se.MODE_KEYWORD}
EXAMPLE_QUERIES = [
    "Entries over 12 hours",
    "Suspicious entries for Helix",
    "Phoenix work in the last week of data",
    "Testing tasks in November",
]


def _use_example(query: str) -> None:
    st.session_state.search_query = query
    st.session_state.search_mode = "AI search (Groq)" if get_api_key() else "Rule-based search (no AI)"
    st.session_state.search_requested = True


def _manual_filters(data: pd.DataFrame) -> tuple[list, list, tuple | None, tuple]:
    with st.expander("Advanced filters (applied with Pandas, no AI)"):
        c1, c2 = st.columns(2)
        projects = c1.multiselect("Project", sorted(p for p in data["project_clean"].unique() if p),
                                  key="adv_projects")
        statuses = c2.multiselect("Review status", se.REVIEW_STATUSES, key="adv_status")
        dates = data["date_parsed"].dropna()
        date_range = None
        c3, c4 = st.columns(2)
        if not dates.empty:
            picked = c3.date_input("Date range", value=(dates.min().date(), dates.max().date()),
                                   min_value=dates.min().date(), max_value=dates.max().date(), key="adv_dates")
            if isinstance(picked, (list, tuple)) and len(picked) == 2:
                full = (dates.min().date(), dates.max().date())
                date_range = None if tuple(picked) == full else tuple(picked)
        hours = c4.slider("Hours per entry", 0.0, 24.0, (0.0, 24.0), step=0.5, key="adv_hours")
    return projects, statuses, date_range, hours


def page_search(bundle: dict) -> None:
    st.title("🔍 Search Records")
    report = bundle["report"]
    if report.data is None:
        show_blocking_errors(report)
        return
    data = report.data
    service = get_service()
    st.write("Search every timesheet row, including flagged and invalid ones. **AI search** understands plain "
             "English, **Rule-based search** reads simple phrases without AI (hours, project names, status words, "
             "months, \"last week\"), and **Exact keywords** matches the words you type.")

    if "search_query" not in st.session_state and st.session_state.get("last_search_query"):
        st.session_state.search_query = st.session_state.last_search_query
    mode_names = list(SEARCH_MODES)
    with st.form("search_form", border=False):
        c1, c2 = st.columns([5, 1])
        query = c1.text_input("Search records", key="search_query", label_visibility="collapsed",
                              placeholder="e.g. suspicious Phoenix entries over 12 hours in the last week of data")
        submitted = c2.form_submit_button("Search", type="primary", width="stretch")
        mode_label = st.radio("Search mode", mode_names, index=0 if service.available else 1, horizontal=True,
                              key="search_mode")
    st.caption("Try: ")
    cols = st.columns(len(EXAMPLE_QUERIES))
    for col, example in zip(cols, EXAMPLE_QUERIES):
        col.button(example, on_click=_use_example, args=(example,), width="stretch", key=f"ex_{example}")

    mode = SEARCH_MODES[mode_label]
    if mode == se.MODE_AI and not service.available:
        st.info(f"AI search needs a Groq key. {service.unavailable_reason} Rule-based search will be used.")

    run_now = submitted or st.session_state.pop("search_requested", False)
    if run_now and query.strip():
        cache_key = f"{dataset_key()}|{mode}|{query.strip().lower()}"
        cache = st.session_state.search_cache
        if cache_key not in cache:
            with st.spinner("Searching..."):
                cache[cache_key] = se.run_search(data, query, mode, service)
        st.session_state.last_search_key = cache_key
        st.session_state.last_search_query = query.strip()
    elif run_now:
        st.session_state.pop("last_search_key", None)
        st.session_state.pop("last_search_query", None)

    outcome: se.SearchOutcome | None = st.session_state.search_cache.get(st.session_state.get("last_search_key", ""))
    if outcome is not None and not outcome.results.empty and not outcome.results.index.isin(data.index).all():
        outcome = None  # results belong to a different file

    if outcome is None:
        base = se.result_view(data).sort_values(["date", "entry_id"], kind="mergesort")
        st.caption("No search yet: showing all records. Use the search bar or the advanced filters.")
    else:
        base = outcome.results
        st.markdown(f"**Results for:** \"{st.session_state.get('last_search_query', '')}\"")
        if outcome.refused:
            st.warning(outcome.message)
        else:
            if outcome.mode_used == se.MODE_AI and outcome.filters is not None:
                st.markdown(f'<span class="source-tag">🤖 AI search with Groq · model <code>{outcome.model}</code> · '
                            "the AI only built the filters below; Pandas found and counted the records</span>",
                            unsafe_allow_html=True)
                understood = pd.DataFrame(outcome.filters.describe(), columns=["Filter", "Value"])
                st.dataframe(understood, hide_index=True, width="stretch")
            elif outcome.mode_used == se.MODE_RULES and outcome.filters is not None:
                st.markdown('<span class="source-tag">🧮 Rule-based search (Python, no AI) · filters read from your '
                            "words</span>", unsafe_allow_html=True)
                understood = pd.DataFrame(outcome.filters.describe(), columns=["Filter", "Value"])
                st.dataframe(understood, hide_index=True, width="stretch")
            elif outcome.mode_used == se.MODE_KEYWORD:
                st.markdown('<span class="source-tag">🔤 Exact keyword search (Pandas, no AI): every word must appear '
                            "in the record</span>", unsafe_allow_html=True)
            if outcome.message:
                st.info(outcome.message)
            for warning in outcome.warnings:
                st.warning(warning)
        if outcome.sent_to_ai:
            with st.expander("What was sent to Groq (IDs removed, no timesheet rows)"):
                st.text(outcome.sent_to_ai)

    projects, statuses, date_range, hours = _manual_filters(data)
    view = base
    if projects:
        view = view[view["project"].str.strip().isin(projects)]
    if statuses:
        view = view[view["review_status"].isin(statuses)]
    if date_range:
        parsed = data.loc[view.index, "date_parsed"]
        view = view[(parsed >= pd.Timestamp(date_range[0])) & (parsed <= pd.Timestamp(date_range[1]))]
    if hours != (0.0, 24.0):
        values = data.loc[view.index, "hours_value"]
        view = view[(values >= hours[0]) & (values <= hours[1])]

    stats = se.summarise_results(view, data)
    m = st.columns(4)
    m[0].metric("Records found", stats["records"])
    m[1].metric("Hours in these records", f"{stats['hours']:,.1f}")
    m[2].metric("Hours counted in totals", f"{stats['hours_in_totals']:,.1f}",
                help="Invalid rows are excluded from project totals.")
    m[3].metric("Flagged for review", stats["flagged"])

    if view.empty:
        st.info("No records match. Try fewer words or remove a filter.")
    else:
        st.dataframe(view, hide_index=True, width="stretch", height=min(560, 38 * (len(view) + 1) + 3),
                     column_config={"row_number": st.column_config.NumberColumn("CSV row"),
                                    "review_notes": st.column_config.TextColumn("Review notes", width="large")})
        st.download_button("Download these records (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="search_results.csv", mime="text/csv")
    st.caption("Counts and hours are calculated with Pandas from the matched rows. Search shows records for review; "
               "it does not rank or compare employees.")


# --------------------------------------------------------------------------- #
# Page 3: Analytics
# --------------------------------------------------------------------------- #
def page_analytics(bundle: dict) -> None:
    st.title("📈 Project Analytics")
    report = bundle["report"]
    if not report.ok:
        show_blocking_errors(report)
        return
    metrics, weekly, tasks = bundle["metrics"], bundle["weekly"], bundle["tasks"]
    colors = project_colors(metrics)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Total effort per project")
        st.plotly_chart(effort_chart(metrics), width="stretch", config={"displaylogo": False})
    with c2:
        st.subheader("Budget utilization")
        fig = utilization_chart(metrics)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        else:
            st.info("No project has a budget above 0 hours.")

    st.subheader("Project-wise hours and budget")
    st.dataframe(metrics_display(metrics), hide_index=True, width="stretch",
                 column_config=METRIC_COLUMN_CONFIG, placeholder="—")
    st.download_button("Download project metrics (CSV)", metrics.to_csv(index=False).encode("utf-8"),
                       file_name="project_metrics.csv", mime="text/csv")

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Budget vs hours logged")
        st.plotly_chart(budget_vs_actual_chart(metrics), width="stretch", config={"displaylogo": False})
    with c4:
        st.subheader("Remaining budget")
        fig = remaining_chart(metrics)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        zero = metrics.loc[metrics["rag_status"] == rag_engine.BUDGET_REVIEW, "project"].tolist()
        if zero:
            st.caption("Not shown (budget review required, budget is 0 hours): " + ", ".join(zero))

    st.subheader("Weekly project effort")
    all_projects = sorted(metrics["project"].tolist())
    selected = st.multiselect("Projects", all_projects, default=all_projects, key="weekly_projects")
    if selected:
        st.plotly_chart(weekly_chart(weekly, colors, selected), width="stretch",
                        config={"displaylogo": False})
    else:
        st.info("Select at least one project.")
    with st.expander("Weekly effort table"):
        pivot = weekly.pivot_table(index="week_label", columns="project", values="hours", aggfunc="sum",
                                   fill_value=0.0, sort=False)
        pivot["Total"] = pivot.sum(axis=1)
        st.dataframe(pivot, width="stretch")

    st.subheader("Project-wise task summaries")
    st.caption("Hours and entries per task description, calculated with Pandas.")
    for project in metrics["project"]:
        sub = tasks[tasks["project"] == project][["task", "hours", "entries"]]
        with st.expander(f"{project} · {len(sub)} task type(s)"):
            st.dataframe(sub, hide_index=True, width="stretch",
                         column_config={"hours": st.column_config.NumberColumn("Hours", format="%.1f"),
                                        "task": "Task", "entries": "Entries"})


# --------------------------------------------------------------------------- #
# Page 4: AI project reports
# --------------------------------------------------------------------------- #
def generate_project_reports(bundle: dict, service: AIService, projects: list[str]) -> None:
    report, metrics = bundle["report"], bundle["metrics"]
    store = st.session_state.ai_reports.setdefault(dataset_key(), {})
    progress = st.progress(0.0, text="Generating AI reports...")
    for i, project in enumerate(projects, start=1):
        row = metrics[metrics["project"] == project].iloc[0]
        period = f"{dp.fmt_date(row['first_date'])} to {dp.fmt_date(row['last_date'])}"
        tasks = dp.tasks_for_prompt(report.data, project)
        summary = service.project_summary(project, tasks, float(row["total_hours"]), int(row["entries"]),
                                          period, row["rag_status"])
        explanation = service.rag_explanation_for_row(row)
        store[project] = {"summary": summary, "explanation": explanation}
        progress.progress(i / len(projects), text=f"Processed {project} ({i}/{len(projects)})")
    progress.empty()


def page_ai_reports(bundle: dict) -> None:
    st.title("🤖 AI Project Reports")
    report = bundle["report"]
    if not report.ok:
        show_blocking_errors(report)
        return
    metrics = bundle["metrics"]
    service = get_service()
    store = st.session_state.ai_reports.setdefault(dataset_key(), {})

    if service.available:
        st.caption(f"Groq model: `{service.model}`. Only task descriptions and Python-calculated figures are sent "
                   "(no raw CSV, no employee IDs). Every AI answer is checked against the Python RAG status.")
    else:
        st.info(f"AI is unavailable: {service.unavailable_reason}")

    c1, c2, _ = st.columns([1, 1, 2])
    generate = c1.button("Generate AI reports", type="primary", width="stretch",
                         disabled=not service.available)
    failed = [p for p, r in store.items() if r["summary"].source == "fallback" or r["explanation"].source == "fallback"]
    retry = c2.button(f"Retry failed items ({len(failed)})", width="stretch",
                      disabled=not (service.available and failed))
    if generate:
        generate_project_reports(bundle, service, metrics["project"].tolist())
    elif retry:
        generate_project_reports(bundle, service, failed)

    if not store:
        st.caption("Showing Python-generated summaries and explanations until AI reports are generated.")

    for _, row in metrics.iterrows():
        project, status = row["project"], row["rag_status"]
        with st.container(border=True):
            st.markdown(f"### {project} &nbsp; {badge(status)}", unsafe_allow_html=True)
            m = st.columns(4)
            m[0].metric("Hours logged", fmt_hours(row["total_hours"]))
            m[1].metric("Budget hours", fmt_hours(row["budget_hours"]))
            m[2].metric("Budget used", fmt_pct(row["budget_used_pct"]))
            m[3].metric("Remaining hours", fmt_hours(row["remaining_hours"]))
            st.caption("Figures and status above are calculated by Python (Pandas + fixed RAG thresholds).")

            result = store.get(project)
            if result is None:
                tasks = dp.tasks_for_prompt(report.data, project)
                summary = AIResult(dp.python_work_summary(project, tasks, float(row["total_hours"]),
                                                          int(row["entries"])), "python",
                                   "AI report not generated yet.")
                explanation = AIResult(rag_engine.python_explanation(project, float(row["total_hours"]),
                                                                     float(row["budget_hours"]),
                                                                     row["budget_used_pct"], status),
                                       "python", "AI report not generated yet.")
            else:
                summary, explanation = result["summary"], result["explanation"]

            left, right = st.columns(2)
            with left:
                st.markdown("**Work summary**")
                st.write(summary.text)
                source_caption(summary)
            with right:
                st.markdown("**Status explanation**")
                st.write(explanation.text)
                source_caption(explanation)

            st.markdown("**Project risks** (rule-based)")
            for risk in dp.project_risks(row, report.data):
                st.markdown(f"- {risk}")


# --------------------------------------------------------------------------- #
# Page 5: Weekly status email
# --------------------------------------------------------------------------- #
def email_preview_markdown(text: str) -> str:
    """Render plain email text safely in Markdown (keep line breaks, no LaTeX)."""
    lines = []
    for line in text.replace("$", "\\$").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            lines.append(line)
        elif stripped and stripped.isupper() and len(stripped) < 50:
            lines.append(f"**{stripped.title()}**  ")  # template section headings
        else:
            lines.append(line + "  ")
    return "\n".join(lines)


def page_email(bundle: dict) -> None:
    st.title("✉️ Weekly Status Email")
    report = bundle["report"]
    if not report.ok:
        show_blocking_errors(report)
        return
    weeks = bundle["weeks"]
    if not weeks:
        st.info("No dated entries are available to build a weekly report.")
        return
    service = get_service()

    week = st.selectbox("Reporting week", weeks, index=len(weeks) - 1,
                        format_func=lambda w: f"Week of {pd.Timestamp(w).strftime('%d %b %Y')}")
    facts = dp.build_report_facts(report.data, report.project_budgets, report.issues, week)
    st.caption("Budget figures and statuses are cumulative up to the end of the selected week.")
    if not service.available:
        st.info(f"AI is unavailable: {service.unavailable_reason} The email will be built from a Python template.")

    key = f"{dataset_key()}|{pd.Timestamp(week).date()}"
    c1, c2, _ = st.columns([1, 1, 2])
    generate = c1.button("Generate email", type="primary", width="stretch")
    regenerate = c2.button("Regenerate", width="stretch", disabled=key not in st.session_state.emails)
    if (generate and key not in st.session_state.emails) or regenerate:
        with st.spinner("Writing the status email..."):
            st.session_state.emails[key] = service.weekly_email(facts)

    result: AIResult | None = st.session_state.emails.get(key)
    if result is None:
        st.info("Click **Generate email** to create the weekly status email.")
    else:
        if result.source == "ai":
            st.success("AI-generated email. Checked by Python: subject line present, every project included, "
                       "all statuses and percentages match the Python calculations.")
        else:
            st.warning("Showing the Python template email.")
        source_caption(result)

        tab_preview, tab_copy = st.tabs(["Email preview", "Copy-ready text"])
        with tab_preview:
            with st.container(border=True):
                st.markdown(email_preview_markdown(result.text))
        with tab_copy:
            st.caption("Use the copy icon in the top-right corner of the box.")
            st.code(result.text, language=None, wrap_lines=True)

        stamp = pd.Timestamp(week).strftime("%Y-%m-%d")
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("Download as TXT", result.text.encode("utf-8"),
                           file_name=f"weekly_status_email_{stamp}.txt", mime="text/plain",
                           width="stretch")
        d2.download_button("Download as Markdown", result.text.encode("utf-8"),
                           file_name=f"weekly_status_email_{stamp}.md", mime="text/markdown",
                           width="stretch")

    with st.expander("Facts sent to the AI (calculated by Python - no raw CSV, no employee IDs)"):
        st.text(dp.facts_to_prompt_text(facts))


# --------------------------------------------------------------------------- #
# Page 6: Data quality and testing
# --------------------------------------------------------------------------- #
def page_quality(bundle: dict) -> None:
    st.title("🧪 Data Quality & Testing")
    report = bundle["report"]
    st.caption("Flags are prompts for human review, not judgements about any employee. Nothing is deleted.")

    if report.data is None:
        for err in report.errors:
            st.error(err)
        st.subheader("Self-checks")
        st.dataframe(pd.DataFrame(rag_engine.self_check_cases()), hide_index=True, width="stretch")
        return

    data, issues = report.data, report.issues
    c = st.columns(5)
    c[0].metric("Rows", report.total_rows)
    c[1].metric("Used in calculations", report.included_rows)
    c[2].metric("Suspicious (kept)", report.suspicious_rows)
    c[3].metric("Invalid (excluded)", report.invalid_rows)
    c[4].metric("Warnings", int((issues["severity"] == WARNING).sum()) if not issues.empty else 0)

    view_cols = ["row_number"] + REQUIRED_COLUMNS + ["review_status", "review_notes"]
    tabs = st.tabs(["Suspicious entries", "Entries > 12 hours", "Invalid records", "Zero-budget projects",
                    "Validation warnings", "Self-checks"])

    with tabs[0]:
        sub = data[data["review_status"] == SUSPICIOUS][view_cols]
        if sub.empty:
            st.success("No suspicious entries.")
        else:
            st.write(f"{len(sub)} suspicious entr{'y' if len(sub) == 1 else 'ies'} - kept in all totals, "
                     "flagged for review.")
            st.dataframe(sub, hide_index=True, width="stretch")

    with tabs[1]:
        sub = data[data["hours_value"] > dp.LONG_ENTRY_HOURS][view_cols]
        if sub.empty:
            st.success("No entries above 12 hours.")
        else:
            n24 = int((data["hours_value"] == 24).sum())
            st.write(f"{len(sub)} entr{'y' if len(sub) == 1 else 'ies'} above 12 hours"
                     + (f", including {n24} entr{'y' if n24 == 1 else 'ies'} of exactly 24 hours" if n24 else "")
                     + ". Original values are unchanged.")
            st.dataframe(sub, hide_index=True, width="stretch")

    with tabs[2]:
        sub = data[data["review_status"] == INVALID][view_cols]
        if sub.empty:
            st.success("No invalid records.")
        else:
            st.write(f"{len(sub)} invalid row(s) - excluded from calculations and listed here for correction.")
            st.dataframe(sub, hide_index=True, width="stretch")

    with tabs[3]:
        if bundle.get("metrics") is not None:
            zero = bundle["metrics"][bundle["metrics"]["rag_status"] == rag_engine.BUDGET_REVIEW]
            if zero.empty:
                st.success("No zero-budget projects.")
            else:
                for _, row in zero.iterrows():
                    st.warning(f"**{row['project']}**: budget is 0 hours, {row['total_hours']:,.1f} hours logged "
                               f"across {int(row['entries'])} entries. Budget used % is not calculated (division "
                               "by zero is avoided) and the project is marked BUDGET REVIEW.")
        else:
            st.info("Project metrics are not available because the file has blocking errors.")

    with tabs[4]:
        if report.warnings:
            for w in report.warnings:
                st.warning(w)
        else:
            st.success("No dataset-level warnings.")
        st.markdown("**Full issue log** (one row per issue found)")
        if issues.empty:
            st.write("No issues found.")
        else:
            st.dataframe(issues, hide_index=True, width="stretch")
            st.download_button("Download issue log (CSV)", issues.to_csv(index=False).encode("utf-8"),
                               file_name="validation_issues.csv", mime="text/csv")

    with tabs[5]:
        st.write("Quick deterministic checks of the RAG thresholds and the AI-output guard, run live in the app. "
                 "The full automated suite is in `tests/test_app.py` (run `python -m pytest -v`).")
        checks = pd.DataFrame(rag_engine.self_check_cases())
        passed = int((checks["result"] == "PASS").sum())
        (st.success if passed == len(checks) else st.error)(f"{passed} of {len(checks)} self-checks passed.")
        st.dataframe(checks, hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def sidebar(bundle: dict) -> str:
    with st.sidebar:
        st.markdown("## 📊 Timesheet Status Reporter")
        st.caption("AI-59 · Streamlit · Groq · Pandas")
        page = st.radio("Navigate", PAGES, format_func=lambda p: f"{PAGE_ICONS[p]}  {p}",
                        label_visibility="collapsed", key="page")
        st.divider()
        st.markdown("**Data source**")
        st.caption(st.session_state.source_name)
        report = bundle["report"]
        if report.ok:
            st.caption(f"{report.total_rows} rows · {report.included_rows} used · "
                       f"{report.rows_needing_review} flagged")
        else:
            st.caption("⚠️ File has blocking errors")
        st.markdown("**AI service**")
        if get_api_key():
            st.caption(f"✅ Groq API key found · model `{get_model_name()}`")
        else:
            st.caption("⚠️ No GROQ_API_KEY found - Python fallbacks are used")
        st.divider()
        st.caption(RESPONSIBLE_AI_NOTE)
    return page


def main() -> None:
    init_state()
    if not st.session_state.raw_bytes and st.session_state.is_sample:
        st.error(f"The sample dataset was not found at {SAMPLE_PATH}. Upload a CSV on the Timesheet Upload page.")
    bundle = analyse(st.session_state.raw_bytes)
    page = sidebar(bundle)
    renderers = {
        "Dashboard": page_dashboard,
        "Timesheet Upload": page_upload,
        "Search Records": page_search,
        "Project Analytics": page_analytics,
        "AI Project Reports": page_ai_reports,
        "Weekly Status Email": page_email,
        "Data Quality & Testing": page_quality,
    }
    try:
        renderers[page](bundle)
    except Exception as exc:  # noqa: BLE001 - show a clear message instead of crashing
        st.error(f"Something went wrong while showing this page: {type(exc).__name__}: {exc}")
        with st.expander("Technical details"):
            st.exception(exc)
    st.divider()
    st.caption(RESPONSIBLE_AI_NOTE)


main()
