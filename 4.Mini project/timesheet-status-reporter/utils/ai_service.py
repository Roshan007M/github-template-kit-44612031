"""
Groq API integration.

* The API key is read from Streamlit secrets or a local .env file - never hardcoded.
* The model name comes from GROQ_MODEL (secrets or .env), default openai/gpt-oss-120b.
* Only the minimum facts each prompt needs are sent: no raw CSV, no employee IDs.
* Every AI response is checked by utils.rag_engine. Any error, empty response,
  malformed output or status mismatch returns a Python-generated fallback, so the
  app never crashes and never shows an AI-invented status or number.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import groq
from dotenv import load_dotenv

from utils import data_processor as dp
from utils import rag_engine

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 2
TEMPERATURE = 0.2

SOURCE_AI = "ai"
SOURCE_FALLBACK = "fallback"
SOURCE_PYTHON = "python"


@dataclass
class AIResult:
    """Text shown to the user plus where it came from."""

    text: str
    source: str  # "ai" (validated AI text), "fallback" (AI failed or rejected), "python" (AI not applicable)
    message: str = ""  # why the fallback was used
    model: str = ""
    raw_ai_text: str = ""  # the rejected AI text, kept for transparency

    @property
    def is_ai(self) -> bool:
        return self.source == SOURCE_AI


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _read_setting(name: str) -> str | None:
    """Read a setting from Streamlit secrets first, then from the environment / .env file."""
    try:
        import streamlit as st

        if name in st.secrets:
            value = str(st.secrets[name]).strip()
            if value:
                return value
    except Exception:  # noqa: BLE001 - no secrets file, or not running inside Streamlit
        pass
    load_dotenv(ROOT / ".env", override=False)
    value = os.getenv(name, "").strip()
    return value or None


def get_api_key() -> str | None:
    # TIMESHEET_DISABLE_AI=1 switches AI off (used by the automated tests so they never call Groq).
    if os.getenv("TIMESHEET_DISABLE_AI") == "1":
        return None
    return _read_setting("GROQ_API_KEY")


def get_model_name() -> str:
    return _read_setting("GROQ_MODEL") or DEFAULT_MODEL


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
def load_prompt(name: str, directory: Path = PROMPTS_DIR) -> tuple[str, str]:
    """Load a prompt file with [SYSTEM] and [USER] sections. Returns (system, user)."""
    text = (directory / name).read_text(encoding="utf-8")
    match = re.search(r"\[SYSTEM\](.*?)\[USER\](.*)", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Prompt file {name} must contain [SYSTEM] and [USER] sections.")
    return match.group(1).strip(), match.group(2).strip()


def render(template: str, **values) -> str:
    """Replace {placeholders}. Unknown braces in the template are left untouched."""
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", str(value))
    return out


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
class AIService:
    """Wraps the Groq client. Pass `client` to inject a fake client in tests."""

    def __init__(self, api_key: str | None = None, model: str | None = None, client=None,
                 timeout: float = DEFAULT_TIMEOUT_SECONDS, max_retries: int = DEFAULT_MAX_RETRIES,
                 read_settings: bool = True):
        self.model = model or (get_model_name() if read_settings else DEFAULT_MODEL)
        self.client = client
        self.unavailable_reason = ""
        self.sent_prompts: list[dict] = []  # exactly what was sent, for auditing and tests
        if self.client is None:
            key = api_key if api_key is not None else (get_api_key() if read_settings else None)
            if not key:
                self.unavailable_reason = (
                    "No Groq API key found. Add GROQ_API_KEY to .streamlit/secrets.toml or to a .env file. "
                    "Python-generated text is shown instead."
                )
            else:
                try:
                    self.client = groq.Groq(api_key=key, timeout=timeout, max_retries=max_retries)
                except Exception as exc:  # noqa: BLE001
                    self.unavailable_reason = f"Could not start the Groq client ({type(exc).__name__})."

    @property
    def available(self) -> bool:
        return self.client is not None

    # ---- low-level call ---------------------------------------------------- #
    def _complete(self, system: str, user: str, max_tokens: int) -> tuple[str | None, str | None]:
        """Call Groq. Returns (text, None) on success or (None, error_message)."""
        if not self.available:
            return None, self.unavailable_reason
        self.sent_prompts.append({"system": system, "user": user})
        kwargs = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": TEMPERATURE,
            "max_completion_tokens": max_tokens,
        }
        reasoning_model = self.model.startswith("openai/gpt-oss")
        if reasoning_model:
            kwargs["reasoning_effort"] = "low"
            kwargs["include_reasoning"] = False
        try:
            try:
                response = self.client.chat.completions.create(**kwargs)
            except groq.BadRequestError:
                if not reasoning_model:
                    raise
                # Some accounts/models reject the reasoning options: retry once without them.
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("include_reasoning", None)
                response = self.client.chat.completions.create(**kwargs)
        except groq.AuthenticationError:
            return None, "Groq rejected the API key (invalid or expired). Check GROQ_API_KEY."
        except groq.PermissionDeniedError:
            return None, "Groq denied access for this API key or model (403)."
        except groq.NotFoundError:
            return None, f"Model '{self.model}' was not found on Groq. Set GROQ_MODEL to an available model."
        except groq.RateLimitError:
            return None, "Groq rate limit reached. Wait a minute and use 'Retry failed items'."
        except groq.APITimeoutError:
            return None, "The Groq request timed out. Check your connection and try again."
        except groq.APIConnectionError:
            return None, "Could not connect to the Groq API (network error). Check your internet connection."
        except groq.BadRequestError as exc:
            return None, f"Groq rejected the request (400): {getattr(exc, 'message', exc)}"
        except groq.InternalServerError:
            return None, "Groq had a server error. Please try again shortly."
        except groq.APIStatusError as exc:
            return None, f"Groq API error (HTTP {getattr(exc, 'status_code', '?')})."
        except Exception as exc:  # noqa: BLE001 - the app must never crash on an AI call
            return None, f"Unexpected error while calling Groq: {type(exc).__name__}."

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError):
            return None, "The Groq response was malformed (no message content)."
        if content is None or not str(content).strip():
            return None, "Groq returned an empty response."
        return str(content).strip(), None

    # ---- AI feature 1: project work summary --------------------------------- #
    def project_summary(self, project: str, tasks: list[dict], total_hours: float, entries: int,
                        period: str, status: str) -> AIResult:
        fallback = dp.python_work_summary(project, tasks, total_hours, entries)
        if not tasks:
            return AIResult(fallback, SOURCE_FALLBACK, "No task descriptions are available for this project.")
        task_text = "\n".join(f"- {t['task']} ({t['hours']:g} hours, {t['entries']} entries)" for t in tasks)
        try:
            system, user_tpl = load_prompt("project_summary.txt")
        except (OSError, ValueError) as exc:
            return AIResult(fallback, SOURCE_FALLBACK, f"Prompt file problem: {exc}")
        user = render(user_tpl, project=project, period=period, total_hours=f"{total_hours:g}", tasks=task_text)
        text, error = self._complete(system, user, max_tokens=700)
        if error:
            return AIResult(fallback, SOURCE_FALLBACK, error)
        allowed_hours = [t["hours"] for t in tasks] + [total_hours]
        ok, reason, cleaned = rag_engine.validate_summary(text, status, project, allowed_hours)
        if not ok:
            return AIResult(fallback, SOURCE_FALLBACK, reason, raw_ai_text=text)
        return AIResult(cleaned, SOURCE_AI, model=self.model)

    # ---- AI feature 2: RAG status explanation ------------------------------ #
    def rag_explanation(self, project: str, total_hours: float, budget_hours: float,
                        budget_used_pct: float, remaining_hours: float, remaining_pct: float,
                        over_budget_pct: float, status: str,
                        prompt_file: str = "rag_explanation.txt") -> AIResult:
        fallback = rag_engine.python_explanation(project, total_hours, budget_hours, budget_used_pct, status)
        if status == rag_engine.BUDGET_REVIEW:
            return AIResult(fallback, SOURCE_PYTHON,
                            "Zero-budget project: there is no RAG status to explain, so a Python budget-review "
                            "message is shown and the AI is not asked.")
        if remaining_hours >= 0:
            remaining_text = f"{remaining_hours:g} hours left ({remaining_pct:.2f}% of budget)"
        else:
            remaining_text = f"over budget by {abs(remaining_hours):g} hours ({over_budget_pct:.2f}% above budget)"
        try:
            system, user_tpl = load_prompt(prompt_file)
        except (OSError, ValueError) as exc:
            return AIResult(fallback, SOURCE_FALLBACK, f"Prompt file problem: {exc}")
        user = render(user_tpl, project=project, total_hours=f"{total_hours:g}", budget_hours=f"{budget_hours:g}",
                      budget_used_pct=f"{budget_used_pct:.2f}", remaining_text=remaining_text, status=status)
        text, error = self._complete(system, user, max_tokens=600)
        if error:
            return AIResult(fallback, SOURCE_FALLBACK, error)
        allowed_pct = [budget_used_pct, remaining_pct, over_budget_pct,
                       rag_engine.GREEN_LIMIT, rag_engine.AMBER_LIMIT]
        allowed_hours = [total_hours, budget_hours, remaining_hours, abs(remaining_hours), 12.0, 24.0]
        ok, reason, cleaned = rag_engine.validate_rag_explanation(text, status, project, allowed_pct, allowed_hours)
        if not ok:
            return AIResult(fallback, SOURCE_FALLBACK, reason, raw_ai_text=text)
        return AIResult(cleaned, SOURCE_AI, model=self.model)

    def rag_explanation_for_row(self, row, prompt_file: str = "rag_explanation.txt") -> AIResult:
        """Convenience wrapper for one row of data_processor.compute_project_metrics()."""
        return self.rag_explanation(
            project=row["project"], total_hours=float(row["total_hours"]), budget_hours=float(row["budget_hours"]),
            budget_used_pct=row["budget_used_pct"], remaining_hours=row["remaining_hours"],
            remaining_pct=row["remaining_pct"], over_budget_pct=row["over_budget_pct"],
            status=row["rag_status"], prompt_file=prompt_file,
        )

    # ---- AI feature 4: natural-language record search ---------------------- #
    def interpret_search(self, masked_query: str, context: str) -> tuple[str | None, str | None]:
        """Ask Groq to turn a search question into a JSON filter.

        `masked_query` must already have employee and entry IDs removed
        (utils.search_engine.extract_identifiers). Returns (raw_text, error).
        The caller validates the JSON before using it.
        """
        try:
            system, user_tpl = load_prompt("search_query.txt")
        except (OSError, ValueError) as exc:
            return None, f"Prompt file problem: {exc}"
        user = render(user_tpl, context=context, query=masked_query)
        return self._complete(system, user, max_tokens=600)

    # ---- AI feature 3: weekly stakeholder email ----------------------------- #
    def weekly_email(self, facts: dict) -> AIResult:
        fallback = dp.render_template_email(facts)
        try:
            system, user_tpl = load_prompt("weekly_email.txt")
        except (OSError, ValueError) as exc:
            return AIResult(fallback, SOURCE_FALLBACK, f"Prompt file problem: {exc}")
        user = render(user_tpl, facts=dp.facts_to_prompt_text(facts))
        text, error = self._complete(system, user, max_tokens=2500)
        if error:
            return AIResult(fallback, SOURCE_FALLBACK, error)
        project_status = {p["project"]: p["status"] for p in facts["projects"]}
        ok, problems = rag_engine.validate_email(text, project_status, facts["overall_status"],
                                                 dp.allowed_email_percentages(facts))
        if not ok:
            return AIResult(fallback, SOURCE_FALLBACK, " ".join(problems[:4]), raw_ai_text=text)
        return AIResult(text, SOURCE_AI, model=self.model)
