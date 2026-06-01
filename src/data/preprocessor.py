"""
Preprocessing pipeline: cleaning, feature engineering, encoding, imputation.

Design choices
--------------
- A single fitted `Preprocessor` object owns all the state needed to transform
  raw application rows into model-ready features. It is pickled alongside the
  model so inference uses the *exact* same transforms as training.
- Domain feature engineering (age, ratios, the DAYS_EMPLOYED anomaly) is done
  before encoding because these engineered features are highly predictive and
  also feed the human-readable decision rules.
- Categoricals are label/ordinal encoded (kept compact for tree models like
  LightGBM, which handle this well). Unseen categories at inference map to -1.
- Numeric missing values are median-imputed; categorical missing -> "MISSING".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"
DAYS_EMPLOYED_ANOMALY = 365243


@dataclass
class Preprocessor:
    """Stateful, fittable preprocessor for the application table."""

    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    feature_cols: list[str] = field(default_factory=list)
    medians: dict[str, float] = field(default_factory=dict)
    category_maps: dict[str, dict] = field(default_factory=dict)
    fitted: bool = False

    # ----- Feature engineering ----------------------------------------------
    @staticmethod
    def engineer(df: pd.DataFrame) -> pd.DataFrame:
        """Add domain features. Pure function; safe for train and inference."""
        df = df.copy()

        # The famous DAYS_EMPLOYED == 365243 sentinel -> treat as missing.
        if "DAYS_EMPLOYED" in df:
            df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY).astype(int)
            df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_ANOMALY, np.nan)

        if "DAYS_BIRTH" in df:
            df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365).round(2)
        if "DAYS_EMPLOYED" in df:
            df["YEARS_EMPLOYED"] = (-df["DAYS_EMPLOYED"] / 365).round(2)
        if {"DAYS_EMPLOYED", "DAYS_BIRTH"}.issubset(df.columns):
            df["EMPLOYED_TO_AGE"] = (df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]).round(4)

        if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(df.columns):
            df["CREDIT_INCOME_RATIO"] = (df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]).round(3)
        if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(df.columns):
            df["ANNUITY_INCOME_RATIO"] = (df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]).round(4)
        if {"AMT_ANNUITY", "AMT_CREDIT"}.issubset(df.columns):
            df["CREDIT_TERM"] = (df["AMT_ANNUITY"] / df["AMT_CREDIT"]).round(5)
        if {"AMT_CREDIT", "AMT_GOODS_PRICE"}.issubset(df.columns):
            df["CREDIT_GOODS_RATIO"] = (df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]).round(3)

        # Average of external scores (strongest signal in this dataset).
        ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df]
        if ext_cols:
            df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1).round(4)
            df["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1).round(4)

        if {"CNT_CHILDREN", "CNT_FAM_MEMBERS"}.issubset(df.columns):
            df["INCOME_PER_PERSON"] = (
                df.get("AMT_INCOME_TOTAL", 0) / df["CNT_FAM_MEMBERS"].replace(0, 1)
            ).round(0)

        # Replace any infinities created by ratios.
        df = df.replace([np.inf, -np.inf], np.nan)
        return df

    # ----- Fit / transform ---------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        df = self.engineer(df)
        drop = {ID_COL, TARGET_COL}
        features = [c for c in df.columns if c not in drop]

        self.numeric_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
        self.categorical_cols = [c for c in features if c not in self.numeric_cols]

        # Median imputation values.
        self.medians = {c: float(df[c].median()) for c in self.numeric_cols}
        for c in self.numeric_cols:
            if np.isnan(self.medians[c]):
                self.medians[c] = 0.0

        # Build category -> integer maps (0..k-1); MISSING gets its own code.
        self.category_maps = {}
        for c in self.categorical_cols:
            cats = df[c].fillna("MISSING").astype(str).unique().tolist()
            self.category_maps[c] = {cat: i for i, cat in enumerate(sorted(cats))}

        self.feature_cols = self.numeric_cols + self.categorical_cols
        self.fitted = True
        logger.info("Preprocessor fitted: %d numeric, %d categorical features",
                    len(self.numeric_cols), len(self.categorical_cols))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        df = self.engineer(df)

        out = pd.DataFrame(index=df.index)
        for c in self.numeric_cols:
            col = df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
            out[c] = pd.to_numeric(col, errors="coerce").fillna(self.medians[c])
        for c in self.categorical_cols:
            mapping = self.category_maps[c]
            raw = df[c] if c in df.columns else pd.Series("MISSING", index=df.index)
            raw = raw.fillna("MISSING").astype(str)
            out[c] = raw.map(mapping).fillna(-1).astype(int)  # unseen -> -1

        return out[self.feature_cols]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
