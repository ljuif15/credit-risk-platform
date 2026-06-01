"""Evaluation metrics for the credit-risk classifier.

Because defaults are rare (~8% positive rate), accuracy is misleading. We report
ROC-AUC and PR-AUC (the headline metrics requested), plus KS statistic and a
confusion matrix at a chosen probability threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov: max separation between good/bad cumulative dists."""
    order = np.argsort(y_prob)[::-1]
    y_true = np.asarray(y_true)[order]
    cum_bad = np.cumsum(y_true) / max(y_true.sum(), 1)
    cum_good = np.cumsum(1 - y_true) / max((1 - y_true).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def evaluate(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Return a dict of evaluation metrics."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "ks_statistic": ks_statistic(y_true, y_prob),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_rate": float(y_true.mean()),
        "n_samples": int(len(y_true)),
    }


def pretty_print(metrics: dict) -> str:
    cm = metrics["confusion_matrix"]
    return (
        f"ROC-AUC : {metrics['roc_auc']:.4f}\n"
        f"PR-AUC  : {metrics['pr_auc']:.4f}\n"
        f"KS      : {metrics['ks_statistic']:.4f}\n"
        f"Precision/Recall/F1 @ {metrics['threshold']:.2f}: "
        f"{metrics['precision']:.3f} / {metrics['recall']:.3f} / {metrics['f1']:.3f}\n"
        f"Confusion: TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}"
    )


# ===========================================================================
# Business decision-rule derivation (model interpretation)
# ===========================================================================
# The production model (LightGBM) is an accurate but opaque ensemble. To bridge
# ML and credit policy we fit a shallow, interpretable *surrogate* decision tree
# that mimics the model's risk predictions. Each root-to-leaf path becomes a
# plain-English IF/THEN rule, annotated with the observed historical default
# rate and population coverage. These auditable rules live with evaluation
# because they quantify and explain what the model learned.
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, _tree

from src.data.preprocessor import TARGET_COL, Preprocessor
from src.utils.config import config
from src.utils.helpers import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _readable_feature(name: str) -> str:
    """Make engineered feature names friendlier for business users."""
    return {
        "EXT_SOURCE_MEAN": "Average external credit score",
        "EXT_SOURCE_MIN": "Lowest external credit score",
        "EXT_SOURCE_1": "External score 1",
        "EXT_SOURCE_2": "External score 2",
        "EXT_SOURCE_3": "External score 3",
        "CREDIT_INCOME_RATIO": "Credit-to-income ratio",
        "ANNUITY_INCOME_RATIO": "Annuity-to-income ratio",
        "CREDIT_TERM": "Loan term factor",
        "AGE_YEARS": "Age (years)",
        "YEARS_EMPLOYED": "Years employed",
        "AMT_CREDIT": "Loan amount",
        "AMT_INCOME_TOTAL": "Annual income",
    }.get(name, name.replace("_", " ").title())


def _tree_to_rules(tree: DecisionTreeClassifier, feature_names: list[str],
                   X: pd.DataFrame, y: np.ndarray, min_coverage: int = 30) -> list[dict]:
    """Walk a fitted tree and emit one rule per leaf."""
    t = tree.tree_
    feats = [feature_names[i] if i != _tree.TREE_UNDEFINED else None for i in t.feature]
    rules: list[dict] = []

    def recurse(node: int, conditions: list[str], mask: np.ndarray) -> None:
        if t.feature[node] != _tree.TREE_UNDEFINED:
            name = feats[node]
            thr = t.threshold[node]
            col = X[name].values
            recurse(t.children_left[node],
                    conditions + [f"{_readable_feature(name)} <= {thr:.3g}"], mask & (col <= thr))
            recurse(t.children_right[node],
                    conditions + [f"{_readable_feature(name)} > {thr:.3g}"], mask & (col > thr))
        else:
            n = int(mask.sum())
            if n < min_coverage:
                return
            default_rate = float(y[mask].mean()) if n else 0.0
            if default_rate >= config.RISK_MEDIUM_MAX:
                band = "High"
            elif default_rate >= config.RISK_LOW_MAX:
                band = "Medium"
            else:
                band = "Low"
            rules.append({
                "conditions": conditions,
                "risk_band": band,
                "default_rate": round(default_rate, 4),
                "coverage_pct": round(100 * n / len(y), 2),
                "n_applicants": n,
            })

    recurse(0, [], np.ones(len(y), dtype=bool))
    rules.sort(key=lambda r: r["default_rate"], reverse=True)
    return rules


def derive_and_save_rules(df: pd.DataFrame, pre: Preprocessor, model,
                          max_depth: int = 4) -> list[dict]:
    """Fit a surrogate tree on the model's predictions and extract rules."""
    logger.info("Deriving business rules via surrogate decision tree...")
    X = pre.transform(df)

    model_prob = model.predict_proba(X)[:, 1]
    surrogate_target = (model_prob >= config.RISK_MEDIUM_MAX).astype(int)

    surrogate = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=max(50, len(X) // 100),
        random_state=config.RANDOM_STATE,
    )
    surrogate.fit(X, surrogate_target)

    # Annotate with *actual* historical default rate where TARGET exists.
    y_actual = df[TARGET_COL].astype(int).values if TARGET_COL in df else surrogate_target
    rules = _tree_to_rules(surrogate, pre.feature_cols, X, y_actual)

    payload = {
        "generated_from": "surrogate decision tree (max_depth=%d)" % max_depth,
        "surrogate_fidelity": round(float((surrogate.predict(X) == surrogate_target).mean()), 4),
        "n_rules": len(rules),
        "rules": rules,
    }
    save_json(payload, config.RULES_PATH)
    logger.info("Saved %d rules (fidelity=%.3f) -> %s",
                len(rules), payload["surrogate_fidelity"], config.RULES_PATH)
    return rules


def format_rule(rule: dict) -> str:
    """Render a rule as a single IF/THEN sentence for the UI."""
    cond = " AND ".join(rule["conditions"]) if rule["conditions"] else "all applicants"
    return (
        f"IF {cond} THEN risk = {rule['risk_band']} "
        f"({rule['default_rate']*100:.1f}% historical default, "
        f"{rule['coverage_pct']}% of book)"
    )
