"""
Exploratory Data Analysis utilities.

Functions here are imported by the Streamlit UI (EDA tab) and can also be run
as a script to print a text report and save charts to ./documents.

Covers the four EDA deliverables:
  - dataset summary
  - data quality observations (missingness, anomalies)
  - feature categorization (demographic / financial / credit-history / behaviour)
  - >= 5 business insights with supporting numbers
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

FEATURE_GROUPS = {
    "Demographics": [
        "CODE_GENDER", "AGE_YEARS", "DAYS_BIRTH", "CNT_CHILDREN",
        "CNT_FAM_MEMBERS", "NAME_FAMILY_STATUS", "NAME_EDUCATION_TYPE",
    ],
    "Financials": [
        "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "NAME_INCOME_TYPE", "OCCUPATION_TYPE",
    ],
    "Credit history / external": [
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "BUREAU_CREDIT_COUNT", "BUREAU_ACTIVE_COUNT", "BUREAU_TOTAL_DEBT",
    ],
    "Behaviour / housing": [
        "DAYS_EMPLOYED", "YEARS_EMPLOYED", "NAME_HOUSING_TYPE",
        "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "REGION_RATING_CLIENT",
    ],
}


def dataset_summary(df: pd.DataFrame) -> dict:
    target = df["TARGET"] if "TARGET" in df else None
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_numeric": int(df.select_dtypes(include="number").shape[1]),
        "n_categorical": int(df.select_dtypes(exclude="number").shape[1]),
        "default_rate_pct": round(float(target.mean()) * 100, 2) if target is not None else None,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1),
    }


def missingness(df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    miss = df.isna().mean().mul(100).round(2)
    miss = miss[miss > 0].sort_values(ascending=False).head(top)
    return miss.reset_index().rename(columns={"index": "column", 0: "missing_pct"})


def categorize_features(df: pd.DataFrame) -> dict:
    present = set(df.columns)
    return {g: [c for c in cols if c in present] for g, cols in FEATURE_GROUPS.items()}


def default_rate_by(df: pd.DataFrame, col: str, min_n: int = 30) -> pd.DataFrame:
    if col not in df or "TARGET" not in df:
        return pd.DataFrame()
    g = df.groupby(col)["TARGET"].agg(default_rate="mean", n="size").reset_index()
    g = g[g["n"] >= min_n]
    g["default_rate_pct"] = (g["default_rate"] * 100).round(2)
    return g.sort_values("default_rate_pct", ascending=False).drop(columns="default_rate")


def business_insights(df: pd.DataFrame) -> list[str]:
    """Return >= 5 plain-English, number-backed insights."""
    insights: list[str] = []
    if "TARGET" not in df:
        return ["No TARGET column present; insights require labelled data."]

    base = df["TARGET"].mean() * 100
    insights.append(f"Overall default rate is {base:.2f}% — the data is highly imbalanced, "
                    "so ROC-AUC / PR-AUC (not accuracy) drive model evaluation.")

    # External score impact.
    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df]
    if ext:
        df_ext = df.assign(_ext=df[ext].mean(axis=1))
        low = df_ext[df_ext["_ext"] < df_ext["_ext"].quantile(0.25)]["TARGET"].mean() * 100
        high = df_ext[df_ext["_ext"] > df_ext["_ext"].quantile(0.75)]["TARGET"].mean() * 100
        insights.append(f"Applicants in the lowest external-score quartile default at {low:.1f}% "
                        f"vs {high:.1f}% in the highest — external scores are the strongest signal.")

    # Age effect.
    if "DAYS_BIRTH" in df:
        age = -df["DAYS_BIRTH"] / 365
        young = df[age < 30]["TARGET"].mean() * 100
        older = df[age >= 50]["TARGET"].mean() * 100
        insights.append(f"Younger applicants (<30) default at {young:.1f}% vs {older:.1f}% for those 50+ — "
                        "age is inversely related to risk.")

    # Credit-to-income.
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(df.columns):
        ratio = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
        hi = df[ratio > ratio.quantile(0.9)]["TARGET"].mean() * 100
        insights.append(f"The top-decile credit-to-income borrowers default at {hi:.1f}%, "
                        f"well above the {base:.1f}% baseline — leverage matters.")

    # Education.
    if "NAME_EDUCATION_TYPE" in df:
        edu = default_rate_by(df, "NAME_EDUCATION_TYPE")
        if not edu.empty:
            worst = edu.iloc[0]
            best = edu.iloc[-1]
            insights.append(
                f"By education, '{worst['NAME_EDUCATION_TYPE']}' has the highest default "
                f"({worst['default_rate_pct']}%) and '{best['NAME_EDUCATION_TYPE']}' the lowest "
                f"({best['default_rate_pct']}%).")

    # DAYS_EMPLOYED anomaly.
    if "DAYS_EMPLOYED" in df:
        anom = (df["DAYS_EMPLOYED"] == 365243).mean() * 100
        if anom > 0:
            insights.append(f"{anom:.1f}% of rows carry the DAYS_EMPLOYED = 365243 sentinel "
                            "(pensioners) — handled as missing in preprocessing.")

    return insights


def main() -> None:
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.loader import load_joined

    df = load_joined()
    print("=== DATASET SUMMARY ===")
    print(dataset_summary(df))
    print("\n=== TOP MISSINGNESS ===")
    print(missingness(df).to_string(index=False))
    print("\n=== FEATURE GROUPS ===")
    for g, cols in categorize_features(df).items():
        print(f"  {g}: {cols}")
    print("\n=== BUSINESS INSIGHTS ===")
    for i, ins in enumerate(business_insights(df), 1):
        print(f"  {i}. {ins}")

    out = Path("documents")
    out.mkdir(exist_ok=True)
    if "TARGET" in df:
        ax = df["TARGET"].value_counts().plot(kind="bar", title="Target distribution")
        ax.set_xlabel("TARGET (1=default)"); ax.set_ylabel("count")
        plt.tight_layout(); plt.savefig(out / "target_distribution.png"); plt.close()
        logger.info("Saved chart -> documents/target_distribution.png")


if __name__ == "__main__":
    main()
