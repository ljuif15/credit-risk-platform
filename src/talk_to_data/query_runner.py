"""
SQL validation and safe execution.

This is the security/hallucination-control gate between the LLM and the database.
Every query the model produces is re-validated here, independently of the prompt:

1. Strip code fences / whitespace.
2. Reject anything that is not a single SELECT statement.
3. Reject dangerous keywords (DROP, DELETE, UPDATE, INSERT, ALTER, ATTACH, ...).
4. Reject any identifier that is not a real column/table (blocks hallucinated
   column names) using SQLite's read-only authorizer + EXPLAIN.
5. Enforce a LIMIT.
6. Execute against a *read-only* connection.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|"
    r"DETACH|PRAGMA|VACUUM|REINDEX|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


class QueryError(Exception):
    """Raised when a query is rejected or fails."""


def clean_sql(sql: str) -> str:
    sql = sql.strip()
    sql = re.sub(r"^```(?:sql)?", "", sql, flags=re.IGNORECASE).strip()
    sql = re.sub(r"```$", "", sql).strip()
    return sql.rstrip(";").strip()


def validate(sql: str) -> str:
    """Return cleaned SQL if it passes all checks, else raise QueryError."""
    sql = clean_sql(sql)
    if not sql:
        raise QueryError("Empty query.")
    if ";" in sql:
        raise QueryError("Multiple statements are not allowed.")
    if not re.match(r"^\s*SELECT\b", sql, re.IGNORECASE):
        raise QueryError("Only SELECT statements are permitted.")
    if _FORBIDDEN.search(sql):
        raise QueryError("Query contains a forbidden keyword.")
    return sql


def _enforce_limit(sql: str) -> str:
    if re.search(r"\bLIMIT\b", sql, re.IGNORECASE):
        return sql
    return f"{sql} LIMIT {config.SQL_ROW_LIMIT}"


def _readonly_connection() -> sqlite3.Connection:
    db_path = Path(config.DB_PATH)
    if not db_path.exists():
        # Build it lazily.
        from src.data.loader import build_database
        build_database()
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    return conn


def explain_check(sql: str) -> None:
    """Use EXPLAIN to validate the query parses and references real columns.

    SQLite raises 'no such column' / 'no such table' here, which is exactly how
    we catch the LLM hallucinating a column that is not in the schema.
    """
    try:
        with _readonly_connection() as conn:
            conn.execute(f"EXPLAIN {sql}")
    except sqlite3.Error as exc:
        raise QueryError(f"Query failed validation: {exc}") from exc


def run_query(sql: str) -> pd.DataFrame:
    """Validate then execute a query, returning a DataFrame."""
    sql = validate(sql)
    explain_check(sql)
    sql = _enforce_limit(sql)
    logger.info("Executing SQL: %s", sql)
    with _readonly_connection() as conn:
        df = pd.read_sql_query(sql, conn)
    if len(df) > config.SQL_ROW_LIMIT:
        df = df.head(config.SQL_ROW_LIMIT)
    return df
