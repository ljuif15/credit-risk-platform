"""Small, dependency-light helper functions shared across the codebase."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.config import config


def risk_band(probability: float) -> str:
    """Map a default probability to a business risk band.

    Bands are configurable via env vars (RISK_LOW_MAX / RISK_MEDIUM_MAX).
    """
    if probability < config.RISK_LOW_MAX:
        return "Low"
    if probability < config.RISK_MEDIUM_MAX:
        return "Medium"
    return "High"


def risk_score(probability: float) -> int:
    """Convert a default probability into a 0-1000 risk score.

    Higher score = higher risk. This is a simple, explainable linear mapping
    that business users find easier to reason about than a raw probability.
    """
    return int(round(max(0.0, min(1.0, probability)) * 1000))


def decision(band: str) -> str:
    """Map a risk band to a recommended credit decision."""
    return {
        "Low": "APPROVE",
        "Medium": "REVIEW",
        "High": "DECLINE",
    }.get(band, "REVIEW")


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def human_money(value: float) -> str:
    """Format a number as a compact currency-ish string for the UI."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    for unit, suffix in ((1_000_000, "M"), (1_000, "K")):
        if abs(value) >= unit:
            return f"{value / unit:.1f}{suffix}"
    return f"{value:,.0f}"
