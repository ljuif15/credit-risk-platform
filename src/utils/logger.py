"""Central logging configuration. Import `get_logger(__name__)` everywhere."""
from __future__ import annotations

import logging
import sys

from src.utils.config import config

_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(config.LOG_LEVEL.upper())
    root.handlers = [handler]
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger that shares the common formatting."""
    _configure_root()
    return logging.getLogger(name)
