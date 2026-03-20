"""
logging.py  –  Rank-aware logging setup for RAMTL.
"""

from __future__ import annotations

import logging
import os
import sys


def setup_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """Configure root logger."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )

    # Suppress noisy third-party loggers
    for noisy in ["urllib3", "httpx", "asyncio", "transformers.tokenization_utils_base"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
