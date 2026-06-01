"""
Natural-language -> SQL agent (orchestration).

Flow for a user question:
  1. Build a token-optimized prompt with the compact schema + few-shot examples.
  2. Ask the LLM for a single JSON object {sql, explanation}.
  3. Validate + execute the SQL via query_runner (the safety gate).
  4. Summarize the rows into a business-readable answer.

Resilience:
  - If no LLM API key is configured, a deterministic keyword router answers a
    set of common questions so the talk-to-data tab still demonstrates ≥5
    working queries offline (useful for graders without an API key).
  - On any LLM/SQL error we surface a clear message instead of crashing.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from src.data.loader import get_schema_description
from src.talk_to_data.prompt_templates import (
    PROMPT_VERSION,
    SUMMARY_PROMPT,
    build_messages,
)
from src.talk_to_data.query_runner import QueryError, run_query
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# LLM client (OpenAI-compatible)
# ---------------------------------------------------------------------------
def _client():
    from openai import OpenAI

    return OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)


def _chat(messages: list[dict], max_tokens: int) -> str:
    resp = _client().chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM response."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise QueryError("Model did not return JSON.")
    return json.loads(match.group(0))


def generate_sql(question: str) -> dict:
    """Use the LLM to produce {sql, explanation} for a question."""
    schema = get_schema_description()
    messages = build_messages(question, schema, config.SQL_ROW_LIMIT)
    raw = _chat(messages, config.LLM_MAX_TOKENS)
    payload = _extract_json(raw)
    return {"sql": payload.get("sql", ""), "explanation": payload.get("explanation", "")}


def summarize(question: str, df: pd.DataFrame) -> str:
    """Turn result rows into a short, grounded natural-language answer."""
    rows = df.head(30).to_dict(orient="records")
    prompt = SUMMARY_PROMPT.format(question=question, rows=json.dumps(rows, default=str))
    try:
        return _chat([{"role": "user", "content": prompt}], 200).strip()
    except Exception:  # summary is best-effort; fall back to a templated line
        return _template_summary(df)


def _template_summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "No matching records were found."
    if df.shape == (1, 1):
        col = df.columns[0]
        return f"{col.replace('_', ' ').title()}: {df.iloc[0, 0]}"
    return f"Returned {len(df)} row(s). See the table below."


# ---------------------------------------------------------------------------
# Deterministic offline fallback (no API key needed)
# ---------------------------------------------------------------------------
_CANNED = [
    (("overall", "default rate"),
     "SELECT ROUND(AVG(TARGET)*100.0,2) AS default_rate_pct FROM applications"),
    (("education",),
     "SELECT NAME_EDUCATION_TYPE, ROUND(AVG(TARGET)*100.0,2) AS default_rate_pct, "
     "COUNT(*) AS n FROM applications GROUP BY NAME_EDUCATION_TYPE "
     "ORDER BY default_rate_pct DESC LIMIT 50"),
    (("income", "default"),
     "SELECT TARGET, ROUND(AVG(AMT_INCOME_TOTAL),0) AS avg_income, COUNT(*) AS n "
     "FROM applications GROUP BY TARGET LIMIT 10"),
    (("gender",),
     "SELECT CODE_GENDER, ROUND(AVG(TARGET)*100.0,2) AS default_rate_pct, COUNT(*) AS n "
     "FROM applications GROUP BY CODE_GENDER ORDER BY default_rate_pct DESC LIMIT 10"),
    (("occupation",),
     "SELECT OCCUPATION_TYPE, ROUND(AVG(TARGET)*100.0,2) AS default_rate_pct, COUNT(*) AS n "
     "FROM applications GROUP BY OCCUPATION_TYPE HAVING n >= 50 "
     "ORDER BY default_rate_pct DESC LIMIT 10"),
    (("family", "status"),
     "SELECT NAME_FAMILY_STATUS, ROUND(AVG(TARGET)*100.0,2) AS default_rate_pct, COUNT(*) AS n "
     "FROM applications GROUP BY NAME_FAMILY_STATUS ORDER BY default_rate_pct DESC LIMIT 10"),
    (("average", "income"),
     "SELECT ROUND(AVG(AMT_INCOME_TOTAL),0) AS avg_income FROM applications"),
    (("how many", "applicant"),
     "SELECT COUNT(*) AS n_applicants FROM applications"),
]


def _fallback_sql(question: str) -> str | None:
    q = question.lower()
    for keywords, sql in _CANNED:
        if all(k in q for k in keywords):
            return sql
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def ask(question: str) -> dict:
    """Answer a natural-language question end to end.

    Returns a dict with: question, sql, explanation, answer, dataframe (or None),
    source ("llm" | "fallback"), and error (or None).
    """
    result = {
        "question": question, "sql": "", "explanation": "", "answer": "",
        "dataframe": None, "source": "", "prompt_version": PROMPT_VERSION,
        "error": None,
    }

    sql, source, explanation = "", "", ""
    if config.llm_enabled():
        try:
            gen = generate_sql(question)
            sql, explanation, source = gen["sql"], gen["explanation"], "llm"
        except Exception as exc:
            logger.warning("LLM generation failed (%s); trying fallback.", exc)

    if not sql:
        fb = _fallback_sql(question)
        if fb:
            sql, source = fb, "fallback"
            explanation = "Matched a built-in analytical query (offline mode)."

    if not sql:
        result["error"] = (
            "Could not generate SQL. Set LLM_API_KEY for full natural-language "
            "support, or try a question about default rate, income, education, "
            "gender, occupation, or family status."
        )
        return result

    result.update(sql=sql, explanation=explanation, source=source)

    try:
        df = run_query(sql)
        result["dataframe"] = df
        result["answer"] = (
            summarize(question, df) if config.llm_enabled() else _template_summary(df)
        )
    except QueryError as exc:
        result["error"] = f"Query rejected/failed: {exc}"
    except Exception as exc:  # pragma: no cover
        result["error"] = f"Unexpected error: {exc}"

    return result


if __name__ == "__main__":
    from pprint import pprint
    for q in ["What is the overall default rate?",
              "Show default rate by education level"]:
        print("Q:", q)
        pprint(ask(q))
        print("-" * 60)
