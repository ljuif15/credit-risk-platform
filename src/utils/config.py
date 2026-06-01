"""
Central configuration for the Credit Risk Intelligence Platform.

All tunable settings live here and can be overridden through environment
variables (loaded from a `.env` file via python-dotenv). Keeping config in one
place means the rest of the codebase never reads `os.environ` directly.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env if present (no error if it is missing).
load_dotenv()


def _root() -> Path:
    """Return the project root regardless of where code is executed from."""
    # src/utils/config.py -> src/utils -> src -> project root
    return Path(__file__).resolve().parents[2]


class Config:
    """Application-wide configuration object."""

    # ----- Paths -------------------------------------------------------------
    ROOT_DIR: Path = _root()
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
    MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", ROOT_DIR / "models"))
    SQL_DIR: Path = ROOT_DIR / "sql"

    # SQLite database used by the talk-to-data layer.
    DB_PATH: Path = Path(os.getenv("DB_PATH", DATA_DIR / "credit_risk.db"))

    # Primary application table file (real Kaggle file or synthetic sample).
    APPLICATION_FILE: str = os.getenv("APPLICATION_FILE", "application_train.csv")
    BUREAU_FILE: str = os.getenv("BUREAU_FILE", "bureau.csv")

    # ----- Model artifacts ---------------------------------------------------
    MODEL_PATH: Path = MODELS_DIR / "credit_risk_model.pkl"
    PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.pkl"
    METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
    RULES_PATH: Path = MODELS_DIR / "decision_rules.json"
    SHAP_BACKGROUND_PATH: Path = MODELS_DIR / "shap_background.pkl"

    # ----- ML hyper-parameters ----------------------------------------------
    RANDOM_STATE: int = int(os.getenv("RANDOM_STATE", "42"))
    TEST_SIZE: float = float(os.getenv("TEST_SIZE", "0.2"))
    # Cap rows used for training so the demo trains quickly. Set to 0 for all.
    MAX_TRAIN_ROWS: int = int(os.getenv("MAX_TRAIN_ROWS", "60000"))

    # Risk-band thresholds applied to the predicted default probability.
    RISK_LOW_MAX: float = float(os.getenv("RISK_LOW_MAX", "0.08"))
    RISK_MEDIUM_MAX: float = float(os.getenv("RISK_MEDIUM_MAX", "0.20"))

    # ----- LLM / talk-to-data ------------------------------------------------
    # OpenAI-compatible. Works with OpenAI, Groq, OpenRouter, Together, etc.
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "400"))

    # Safety guard: hard cap on rows any generated query may return.
    SQL_ROW_LIMIT: int = int(os.getenv("SQL_ROW_LIMIT", "200"))

    # ----- Logging -----------------------------------------------------------
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def ensure_dirs(cls) -> None:
        """Create writable directories if they do not exist."""
        for d in (cls.DATA_DIR, cls.MODELS_DIR):
            Path(d).mkdir(parents=True, exist_ok=True)

    @classmethod
    def llm_enabled(cls) -> bool:
        """Talk-to-data uses the LLM only when an API key is configured."""
        return bool(cls.LLM_API_KEY)


config = Config()
