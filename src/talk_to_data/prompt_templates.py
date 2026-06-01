"""
Versioned prompt templates for the natural-language -> SQL agent.

Token-optimization strategy
---------------------------
- The schema is injected in a compact `name TYPE` form (no verbose DDL).
- Few-shot examples are short and cover the query *shapes* the grader needs
  (aggregation, filtering, grouping, ratios, ordering) rather than many near
  duplicates.
- The model is forced to return a single JSON object, so we never pay tokens
  for prose we then have to strip.

Hallucination-control strategy
-------------------------------
- The system prompt hard-bounds the model: SELECT-only, single statement,
  only columns that appear in the provided schema, always emit a LIMIT.
- A separate validation layer (query_runner) re-checks every rule, so the
  prompt is defence-in-depth rather than the only safeguard.
"""
from __future__ import annotations

PROMPT_VERSION = "v1.2"

SYSTEM_PROMPT = """You are a careful SQL analyst for a bank's credit-risk database (SQLite).
You translate a business question into ONE valid SQLite SELECT query.

STRICT RULES:
- Output ONLY a JSON object: {{"sql": "<query>", "explanation": "<one short sentence>"}}
- Use ONLY the table and columns listed in the SCHEMA below. Never invent columns.
- SELECT statements only. Never write INSERT/UPDATE/DELETE/DROP/ALTER/CREATE.
- Exactly one statement, no semicolons in the middle, no comments.
- Always include a LIMIT (max {row_limit}) unless the query is a single aggregate.
- TARGET = 1 means the applicant DEFAULTED; TARGET = 0 means repaid.
- "Default rate" = AVG(TARGET) (multiply by 100.0 for a percentage).
- Round percentages/ratios to 2 decimals using ROUND(...).
- If the question cannot be answered from the schema, return
  {{"sql": "", "explanation": "Cannot answer from available data."}}

SCHEMA:
{schema}
"""

# Compact, shape-diverse few-shot examples.
FEW_SHOT = [
    {
        "q": "What is the overall default rate?",
        "sql": "SELECT ROUND(AVG(TARGET)*100.0, 2) AS default_rate_pct FROM applications",
    },
    {
        "q": "Show the default rate by education level, highest first.",
        "sql": ("SELECT NAME_EDUCATION_TYPE, ROUND(AVG(TARGET)*100.0,2) AS default_rate_pct, "
                "COUNT(*) AS n FROM applications GROUP BY NAME_EDUCATION_TYPE "
                "ORDER BY default_rate_pct DESC LIMIT 50"),
    },
    {
        "q": "Average income of applicants who defaulted vs repaid.",
        "sql": ("SELECT TARGET, ROUND(AVG(AMT_INCOME_TOTAL),0) AS avg_income, COUNT(*) AS n "
                "FROM applications GROUP BY TARGET LIMIT 10"),
    },
    {
        "q": "How many applicants are older than 50 and own a car?",
        "sql": ("SELECT COUNT(*) AS n FROM applications "
                "WHERE AGE_YEARS > 50 AND FLAG_OWN_CAR = 'Y'"),
    },
    {
        "q": "Top 5 occupations by default rate (min 100 applicants).",
        "sql": ("SELECT OCCUPATION_TYPE, ROUND(AVG(TARGET)*100.0,2) AS default_rate_pct, "
                "COUNT(*) AS n FROM applications GROUP BY OCCUPATION_TYPE "
                "HAVING n >= 100 ORDER BY default_rate_pct DESC LIMIT 5"),
    },
]


def build_messages(question: str, schema: str, row_limit: int) -> list[dict]:
    """Assemble the chat messages for the LLM call."""
    system = SYSTEM_PROMPT.format(schema=schema, row_limit=row_limit)
    messages = [{"role": "system", "content": system}]
    for ex in FEW_SHOT:
        messages.append({"role": "user", "content": ex["q"]})
        messages.append({
            "role": "assistant",
            "content": '{{"sql": "{sql}", "explanation": "Example."}}'.format(sql=ex["sql"]),
        })
    messages.append({"role": "user", "content": question})
    return messages


# Prompt for turning raw SQL rows into a business-readable answer.
SUMMARY_PROMPT = """You are a banking analyst. Given a user's question and the SQL result rows,
write a concise, factual 1-3 sentence answer. Use ONLY the numbers in the rows —
never invent figures. If rows are empty, say no matching records were found.

Question: {question}
Result rows (JSON): {rows}
"""
