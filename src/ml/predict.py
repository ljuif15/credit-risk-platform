"""
Inference, risk scoring, and SHAP-based explainability.

A single `CreditRiskPredictor` loads the model + preprocessor once and serves:
- `predict_one(dict)`  -> probability, risk score (0-1000), band, decision
- `predict_batch(df)`  -> DataFrame with scores/bands
- `explain(dict)`      -> top SHAP feature contributions for one applicant

SHAP uses TreeExplainer when the backend is a tree model (LightGBM), which is
exact and fast. A KernelExplainer fallback covers other backends.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.data.preprocessor import Preprocessor
from src.utils.config import config
from src.utils.helpers import decision, risk_band, risk_score
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CreditRiskPredictor:
    """Loads artifacts and serves predictions + explanations."""

    def __init__(self) -> None:
        if not config.MODEL_PATH.exists() or not config.PREPROCESSOR_PATH.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run `python -m src.ml.train` first."
            )
        self.model = joblib.load(config.MODEL_PATH)
        self.pre: Preprocessor = joblib.load(config.PREPROCESSOR_PATH)
        self._explainer = None
        logger.info("Predictor ready (%d features).", len(self.pre.feature_cols))

    # ----- Prediction --------------------------------------------------------
    def _proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.pre.transform(df)
        probs = self._proba(X)
        out = pd.DataFrame({"default_probability": probs})
        if "SK_ID_CURR" in df.columns:
            out.insert(0, "SK_ID_CURR", df["SK_ID_CURR"].values)
        out["risk_score"] = out["default_probability"].apply(risk_score)
        out["risk_band"] = out["default_probability"].apply(risk_band)
        out["decision"] = out["risk_band"].apply(decision)
        return out

    def predict_one(self, applicant: dict) -> dict:
        df = pd.DataFrame([applicant])
        prob = float(self._proba(self.pre.transform(df))[0])
        band = risk_band(prob)
        return {
            "default_probability": round(prob, 4),
            "risk_score": risk_score(prob),
            "risk_band": band,
            "decision": decision(band),
        }

    # ----- Explainability ----------------------------------------------------
    def _get_explainer(self):
        if self._explainer is not None:
            return self._explainer
        import shap

        try:
            self._explainer = shap.TreeExplainer(self.model)
            logger.info("Using SHAP TreeExplainer.")
        except Exception as exc:  # pragma: no cover
            logger.warning("TreeExplainer failed (%s); using KernelExplainer.", exc)
            bg = joblib.load(config.SHAP_BACKGROUND_PATH)
            self._explainer = shap.KernelExplainer(
                lambda d: self.model.predict_proba(d)[:, 1],
                shap.sample(bg, 50, random_state=config.RANDOM_STATE),
            )
        return self._explainer

    def explain(self, applicant: dict, top_n: int = 10) -> dict:
        """Return the prediction plus the top SHAP feature contributions."""
        df = pd.DataFrame([applicant])
        X = self.pre.transform(df)
        explainer = self._get_explainer()

        shap_values = explainer.shap_values(X)
        # Binary classifiers may return a list [class0, class1].
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        shap_values = np.asarray(shap_values).reshape(-1)

        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(np.asarray(base).reshape(-1)[-1])

        contribs = sorted(
            (
                {
                    "feature": feat,
                    "value": _to_native(X.iloc[0][feat]),
                    "shap": float(sv),
                    "direction": "increases risk" if sv > 0 else "decreases risk",
                }
                for feat, sv in zip(self.pre.feature_cols, shap_values)
            ),
            key=lambda d: abs(d["shap"]),
            reverse=True,
        )

        result = self.predict_one(applicant)
        result["base_value"] = float(base)
        result["top_contributions"] = contribs[:top_n]
        return result


def _to_native(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 4)
    return v


@lru_cache(maxsize=1)
def get_predictor() -> CreditRiskPredictor:
    """Cached singleton so the UI loads artifacts only once."""
    return CreditRiskPredictor()


if __name__ == "__main__":
    # Smoke test against a sample applicant.
    sample = {
        "AMT_INCOME_TOTAL": 180000, "AMT_CREDIT": 600000, "AMT_ANNUITY": 27000,
        "AMT_GOODS_PRICE": 540000, "DAYS_BIRTH": -12000, "DAYS_EMPLOYED": -2000,
        "EXT_SOURCE_1": 0.4, "EXT_SOURCE_2": 0.5, "EXT_SOURCE_3": 0.3,
        "CODE_GENDER": "F", "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_FAMILY_STATUS": "Married", "CNT_CHILDREN": 0,
    }
    p = get_predictor()
    from pprint import pprint
    pprint(p.explain(sample))
