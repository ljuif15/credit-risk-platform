"""
Data loading, synthetic-data generation, and SQLite database construction.

Responsibilities
----------------
- Load the primary application table (real Kaggle file or synthetic sample).
- Generate a statistically plausible synthetic dataset when no real file is
  present, so the platform is always runnable with a single command.
- Optionally enrich the application table with aggregated `bureau.csv` features.
- Build a clean SQLite database used by the talk-to-data layer.

Why synthetic data lives here
-----------------------------
The real Home Credit dataset is ~700 MB and needs a Kaggle login, so it cannot
be committed to git. Folding a small generator into the loader means the loader
is fully self-sufficient: if the real CSVs are absent it fabricates data with
the same schema and a *learnable* default signal, then prefers the real files
the moment you drop them into ./data.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Synthetic data generation (mirrors the Home Credit schema)
# ---------------------------------------------------------------------------
INCOME_TYPES = ["Working", "Commercial associate", "Pensioner", "State servant", "Student"]
EDUCATION = ["Secondary / secondary special", "Higher education",
             "Incomplete higher", "Lower secondary", "Academic degree"]
FAMILY = ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"]
HOUSING = ["House / apartment", "With parents", "Municipal apartment",
           "Rented apartment", "Office apartment", "Co-op apartment"]
OCCUPATION = ["Laborers", "Sales staff", "Core staff", "Managers", "Drivers",
              "High skill tech staff", "Accountants", "Medicine staff", None]
CONTRACT = ["Cash loans", "Revolving loans"]
GENDER = ["M", "F"]

DAYS_EMPLOYED_ANOMALY = 365243


def _generate_application(n_rows: int, seed: int) -> pd.DataFrame:
    """Build a synthetic application table with a learnable default signal."""
    rng = np.random.default_rng(seed)

    ext1 = rng.beta(2, 2, n_rows)
    ext2 = rng.beta(2, 2, n_rows)
    ext3 = rng.beta(2, 2, n_rows)

    age_years = rng.normal(43, 11, n_rows).clip(21, 69)
    days_birth = (-age_years * 365).astype(int)

    employed_years = rng.exponential(6, n_rows).clip(0, 40)
    days_employed = (-employed_years * 365).astype(int)
    # Inject the well-known DAYS_EMPLOYED anomaly for pensioners (365243).
    pensioner = rng.random(n_rows) < 0.18
    days_employed = np.where(pensioner, DAYS_EMPLOYED_ANOMALY, days_employed)

    income = rng.lognormal(mean=11.9, sigma=0.5, size=n_rows).clip(27000, 4_000_000)
    credit = (income * rng.uniform(1.5, 8.0, n_rows)).clip(45000, 4_000_000)
    annuity = credit / rng.uniform(8, 30, n_rows)
    goods_price = credit * rng.uniform(0.8, 1.0, n_rows)

    children = rng.poisson(0.5, n_rows).clip(0, 10)
    fam_members = children + rng.integers(1, 3, n_rows)

    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(100001, 100001 + n_rows),
        "NAME_CONTRACT_TYPE": rng.choice(CONTRACT, n_rows, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(GENDER, n_rows, p=[0.34, 0.66]),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n_rows, p=[0.34, 0.66]),
        "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n_rows, p=[0.69, 0.31]),
        "CNT_CHILDREN": children,
        "AMT_INCOME_TOTAL": income.round(0),
        "AMT_CREDIT": credit.round(0),
        "AMT_ANNUITY": annuity.round(0),
        "AMT_GOODS_PRICE": goods_price.round(0),
        "NAME_INCOME_TYPE": rng.choice(INCOME_TYPES, n_rows,
                                       p=[0.51, 0.23, 0.18, 0.07, 0.01]),
        "NAME_EDUCATION_TYPE": rng.choice(EDUCATION, n_rows,
                                          p=[0.71, 0.24, 0.033, 0.013, 0.004]),
        "NAME_FAMILY_STATUS": rng.choice(FAMILY, n_rows,
                                         p=[0.64, 0.15, 0.10, 0.06, 0.05]),
        "NAME_HOUSING_TYPE": rng.choice(HOUSING, n_rows,
                                        p=[0.89, 0.05, 0.03, 0.015, 0.01, 0.005]),
        "OCCUPATION_TYPE": rng.choice(OCCUPATION, n_rows),
        "DAYS_BIRTH": days_birth,
        "DAYS_EMPLOYED": days_employed,
        "DAYS_REGISTRATION": (-rng.uniform(0, 8000, n_rows)).astype(int),
        "DAYS_ID_PUBLISH": (-rng.uniform(0, 6000, n_rows)).astype(int),
        "CNT_FAM_MEMBERS": fam_members,
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n_rows, p=[0.16, 0.74, 0.10]),
        "REGION_POPULATION_RELATIVE": rng.uniform(0.0002, 0.07, n_rows).round(5),
        "EXT_SOURCE_1": ext1.round(4),
        "EXT_SOURCE_2": ext2.round(4),
        "EXT_SOURCE_3": ext3.round(4),
        "FLAG_PHONE": rng.choice([0, 1], n_rows, p=[0.72, 0.28]),
        "FLAG_EMAIL": rng.choice([0, 1], n_rows, p=[0.94, 0.06]),
    })

    # ----- Build a learnable default signal ---------------------------------
    # External scores are protective; high credit-to-income & youth add risk.
    credit_income = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    z = (
        -2.0
        - 2.6 * (ext1 - 0.5)
        - 2.8 * (ext2 - 0.5)
        - 2.4 * (ext3 - 0.5)
        + 0.12 * (credit_income - credit_income.mean())
        + 0.015 * (40 - age_years)
        + 0.08 * children
        + rng.normal(0, 0.5, n_rows)
    )
    prob = 1 / (1 + np.exp(-z))
    df["TARGET"] = (rng.random(n_rows) < prob).astype(int)

    # ----- Inject realistic missingness -------------------------------------
    for col, frac in [("EXT_SOURCE_1", 0.56), ("EXT_SOURCE_3", 0.20),
                      ("AMT_GOODS_PRICE", 0.001), ("AMT_ANNUITY", 0.001)]:
        mask = rng.random(n_rows) < frac
        df.loc[mask, col] = np.nan

    # A few XNA genders, as in the real data.
    df.loc[rng.random(n_rows) < 0.00001, "CODE_GENDER"] = "XNA"
    return df


def _generate_bureau(app_ids: np.ndarray, seed: int = 7) -> pd.DataFrame:
    """A compact bureau table keyed on SK_ID_CURR for join demonstrations."""
    rng = np.random.default_rng(seed)
    rows = []
    for sk in app_ids:
        for _ in range(rng.integers(0, 4)):
            rows.append({
                "SK_ID_CURR": sk,
                "CREDIT_ACTIVE": rng.choice(["Closed", "Active", "Sold"],
                                            p=[0.6, 0.38, 0.02]),
                "AMT_CREDIT_SUM": round(float(rng.lognormal(11, 1)), 0),
                "AMT_CREDIT_SUM_DEBT": round(float(rng.lognormal(9, 1.5)), 0),
                "CREDIT_DAY_OVERDUE": int(rng.choice([0, 0, 0, 0,
                                                      int(rng.integers(1, 90))])),
            })
    return pd.DataFrame(rows)


def generate_sample_data() -> None:
    """Write synthetic application_train.csv + bureau.csv into the data dir."""
    config.ensure_dirs()
    n = int(config.MAX_TRAIN_ROWS) or 50000
    n = min(max(n, 20000), 50000)
    logger.info("Generating synthetic Home Credit-style data (%d rows)...", n)

    app = _generate_application(n_rows=n, seed=config.RANDOM_STATE)
    app_path = config.DATA_DIR / config.APPLICATION_FILE
    app.to_csv(app_path, index=False)
    logger.info("Wrote %s (%d rows, %d cols)", app_path, len(app), app.shape[1])

    bureau = _generate_bureau(app["SK_ID_CURR"].values[: min(len(app), 20000)])
    bureau_path = config.DATA_DIR / config.BUREAU_FILE
    bureau.to_csv(bureau_path, index=False)
    logger.info("Wrote %s (%d rows)", bureau_path, len(bureau))
    logger.info("Synthetic default rate: %.2f%%", 100 * app["TARGET"].mean())


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _ensure_data_exists() -> None:
    """Generate synthetic data if no application file is present."""
    app_path = config.DATA_DIR / config.APPLICATION_FILE
    if not app_path.exists():
        logger.warning("No application file at %s — generating synthetic data.", app_path)
        generate_sample_data()


def load_application() -> pd.DataFrame:
    """Load the main application table, capping rows for a fast demo."""
    _ensure_data_exists()
    app_path = config.DATA_DIR / config.APPLICATION_FILE
    logger.info("Loading application data from %s", app_path)
    df = pd.read_csv(app_path)

    if config.MAX_TRAIN_ROWS and len(df) > config.MAX_TRAIN_ROWS:
        df = df.sample(n=config.MAX_TRAIN_ROWS, random_state=config.RANDOM_STATE)
        df = df.reset_index(drop=True)
        logger.info("Sampled down to %d rows for the demo.", len(df))
    return df


def load_bureau_aggregates() -> pd.DataFrame | None:
    """Aggregate bureau.csv to one row per SK_ID_CURR, if the file exists."""
    bureau_path = config.DATA_DIR / config.BUREAU_FILE
    if not bureau_path.exists():
        logger.info("No bureau file found; skipping bureau features.")
        return None
    logger.info("Aggregating bureau features from %s", bureau_path)
    bureau = pd.read_csv(bureau_path)
    if "SK_ID_CURR" not in bureau.columns:
        return None

    agg = bureau.groupby("SK_ID_CURR").agg(
        BUREAU_CREDIT_COUNT=("SK_ID_CURR", "size"),
        BUREAU_ACTIVE_COUNT=("CREDIT_ACTIVE",
                             lambda s: (s == "Active").sum()) if "CREDIT_ACTIVE" in bureau else ("SK_ID_CURR", "size"),
        BUREAU_TOTAL_DEBT=("AMT_CREDIT_SUM_DEBT", "sum") if "AMT_CREDIT_SUM_DEBT" in bureau else ("SK_ID_CURR", "size"),
        BUREAU_MAX_OVERDUE=("CREDIT_DAY_OVERDUE", "max") if "CREDIT_DAY_OVERDUE" in bureau else ("SK_ID_CURR", "size"),
    ).reset_index()
    return agg


def load_joined() -> pd.DataFrame:
    """Return the application table enriched with bureau aggregates."""
    df = load_application()
    bureau_agg = load_bureau_aggregates()
    if bureau_agg is not None:
        df = df.merge(bureau_agg, on="SK_ID_CURR", how="left")
        for col in ["BUREAU_CREDIT_COUNT", "BUREAU_ACTIVE_COUNT",
                    "BUREAU_TOTAL_DEBT", "BUREAU_MAX_OVERDUE"]:
            if col in df.columns:
                df[col] = df[col].fillna(0)
        logger.info("Merged bureau aggregates -> shape %s", df.shape)
    return df


# ---------------------------------------------------------------------------
# SQLite database for the talk-to-data layer
# ---------------------------------------------------------------------------
def build_database(df: pd.DataFrame | None = None) -> Path:
    """Write a cleaned, human-readable table into SQLite.

    The talk-to-data agent queries the `applications` table. We add a few
    derived, business-friendly columns (AGE_YEARS, ratios) so analysts can ask
    intuitive questions in natural language.
    """
    config.ensure_dirs()
    if df is None:
        df = load_joined()

    sql_df = df.copy()
    if "DAYS_BIRTH" in sql_df:
        sql_df["AGE_YEARS"] = (-sql_df["DAYS_BIRTH"] / 365).round(1)
    if "DAYS_EMPLOYED" in sql_df:
        emp = pd.to_numeric(sql_df["DAYS_EMPLOYED"], errors="coerce").replace(DAYS_EMPLOYED_ANOMALY, np.nan)
        sql_df["YEARS_EMPLOYED"] = (-emp / 365).round(1)
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(sql_df.columns):
        sql_df["CREDIT_INCOME_RATIO"] = (sql_df["AMT_CREDIT"] / sql_df["AMT_INCOME_TOTAL"]).round(2)
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(sql_df.columns):
        sql_df["ANNUITY_INCOME_RATIO"] = (sql_df["AMT_ANNUITY"] / sql_df["AMT_INCOME_TOTAL"]).round(3)

    db_path = Path(config.DB_PATH)
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        sql_df.to_sql("applications", conn, index=False, if_exists="replace")
        try:
            conn.execute("CREATE INDEX idx_target ON applications(TARGET);")
        except sqlite3.OperationalError:
            pass
        conn.commit()

    logger.info("Built SQLite DB at %s (%d rows)", db_path, len(sql_df))
    return db_path


def get_schema_description(max_cols: int = 40) -> str:
    """Compact schema string for LLM prompts (token-optimized).

    Only column name + simplified type, to keep the prompt small while
    preventing column hallucination.
    """
    db_path = Path(config.DB_PATH)
    if not db_path.exists():
        build_database()
    with sqlite3.connect(db_path) as conn:
        cols = conn.execute("PRAGMA table_info(applications);").fetchall()
        lines = ["Table: applications"]
        for _, name, ctype, *_ in cols[:max_cols]:
            simple = "TEXT" if "CHAR" in ctype.upper() or ctype.upper() == "TEXT" else (
                "REAL" if ctype.upper() in ("REAL", "FLOAT") else "INTEGER")
            lines.append(f"  {name} {simple}")
    return "\n".join(lines)


def main() -> None:
    """CLI: build the DB and print the schema (also generates data if needed)."""
    df = load_joined()
    build_database(df)
    print(get_schema_description())


if __name__ == "__main__":
    main()
