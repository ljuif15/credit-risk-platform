"""Path / environment utilities, including Docker-awareness helpers."""
from __future__ import annotations

import os
from pathlib import Path

from src.utils.config import config


def in_docker() -> bool:
    """Best-effort detection of whether we are running inside a container."""
    if os.getenv("RUNNING_IN_DOCKER") == "1":
        return True
    return Path("/.dockerenv").exists()


def artifacts_ready() -> bool:
    """True when the trained model artifacts exist on disk."""
    return config.MODEL_PATH.exists() and config.PREPROCESSOR_PATH.exists()


def database_ready() -> bool:
    """True when the SQLite database has been built."""
    return Path(config.DB_PATH).exists()


def data_files_present() -> bool:
    """True when at least the primary application CSV is available."""
    return (Path(config.DATA_DIR) / config.APPLICATION_FILE).exists()
