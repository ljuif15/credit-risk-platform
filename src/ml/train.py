"""
Model training pipeline.

Steps:
1. Load + join data, fit the preprocessor.
2. Stratified train/validation split.
3. Train a LightGBM classifier with class-imbalance handling.
4. Evaluate (ROC-AUC, PR-AUC, KS), persist model + preprocessor + metadata.
5. Cache a SHAP background sample and a sliced feature frame for explainability.

Model choice rationale (also in README): LightGBM is the de-facto standard for
the Home Credit tabular problem — it captures non-linear feature interactions,
trains fast, handles missing values natively, and exposes feature importances
that feed both SHAP explanations and the rule-derivation module. Class imbalance
is handled with `scale_pos_weight = (#neg / #pos)` rather than resampling, which
keeps the data distribution intact and calibrates the decision boundary.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from src.data.loader import build_database, load_joined
from src.data.preprocessor import TARGET_COL, Preprocessor
from src.ml.evaluate import evaluate, pretty_print
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _build_model(scale_pos_weight: float):
    """Construct the classifier. Prefer LightGBM; fall back to sklearn GBM."""
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            min_child_samples=50,
            scale_pos_weight=scale_pos_weight,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ), "lightgbm"
    except Exception as exc:  # pragma: no cover - only if lightgbm missing
        logger.warning("LightGBM unavailable (%s); using sklearn GradientBoosting.", exc)
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            l2_regularization=0.1,
            random_state=config.RANDOM_STATE,
        ), "sklearn_hgb"


def train() -> dict:
    config.ensure_dirs()
    logger.info("===== Training credit-risk model =====")

    df = load_joined()
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"'{TARGET_COL}' column not found. Provide application_train.csv with a TARGET."
        )

    # Build the talk-to-data DB from the same data while we have it loaded.
    build_database(df)

    pre = Preprocessor()
    X = pre.fit_transform(df)
    y = df[TARGET_COL].astype(int).values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    n_pos = max(int(y_train.sum()), 1)
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / n_pos
    logger.info("Class balance: %d positives / %d negatives -> scale_pos_weight=%.2f",
                n_pos, n_neg, scale_pos_weight)

    model, model_kind = _build_model(scale_pos_weight)
    logger.info("Training %s ...", model_kind)
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    metrics = evaluate(y_val, val_prob, threshold=config.RISK_MEDIUM_MAX)
    logger.info("Validation metrics:\n%s", pretty_print(metrics))

    # Feature importances (works for both backends).
    importances = getattr(model, "feature_importances_", None)
    feat_imp = {}
    if importances is not None:
        feat_imp = dict(sorted(
            zip(pre.feature_cols, importances.tolist()),
            key=lambda kv: kv[1], reverse=True,
        ))

    # ----- Persist artifacts -------------------------------------------------
    joblib.dump(model, config.MODEL_PATH)
    joblib.dump(pre, config.PREPROCESSOR_PATH)

    # SHAP background: a small representative sample of transformed rows.
    bg = X_train.sample(n=min(200, len(X_train)), random_state=config.RANDOM_STATE)
    joblib.dump(bg, config.SHAP_BACKGROUND_PATH)

    metadata = {
        "model_kind": model_kind,
        "metrics": metrics,
        "scale_pos_weight": scale_pos_weight,
        "n_features": len(pre.feature_cols),
        "feature_cols": pre.feature_cols,
        "top_features": dict(list(feat_imp.items())[:20]),
        "risk_bands": {
            "low_max": config.RISK_LOW_MAX,
            "medium_max": config.RISK_MEDIUM_MAX,
        },
    }
    with open(config.METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info("Saved model -> %s", config.MODEL_PATH)
    logger.info("Saved preprocessor -> %s", config.PREPROCESSOR_PATH)
    logger.info("Saved metadata -> %s", config.METADATA_PATH)

    # Derive business rules now that the model + data are ready.
    try:
        from src.ml.evaluate import derive_and_save_rules
        derive_and_save_rules(df, pre, model)
    except Exception as exc:  # rules are non-critical for training success
        logger.warning("Rule derivation skipped: %s", exc)

    logger.info("===== Training complete =====")
    return metadata


if __name__ == "__main__":
    train()
