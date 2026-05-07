"""
logger.py
─────────
Structured logging: rotating file  +  colour console.
Import `get_logger(__name__)` in every module.
"""

import logging
import logging.handlers
import os
import sys

from config import CFG

_FMT = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
_DATE = "%Y-%m-%d %H:%M:%S"


def _colour(level: int) -> str:
    return {
        logging.DEBUG:    "\033[90m",   # grey
        logging.INFO:     "\033[0m",    # default
        logging.WARNING:  "\033[33m",   # yellow
        logging.ERROR:    "\033[31m",   # red
        logging.CRITICAL: "\033[41m",   # red background
    }.get(level, "\033[0m")


class _ColourFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        return f"{_colour(record.levelno)}{msg}\033[0m"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    if logger.handlers:          # already configured
        return logger

    logger.setLevel(logging.DEBUG)

    # ── console handler ───────────────────────────────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(_ColourFormatter(_FMT, datefmt=_DATE))
    logger.addHandler(ch)

    # ── rotating file handler ─────────────────────────────────────────────────
    os.makedirs(CFG.log_dir, exist_ok=True)
    fh = logging.handlers.RotatingFileHandler(
        os.path.join(CFG.log_dir, "drowsiness.log"),
        maxBytes=5 * 1024 * 1024,   # 5 MB per file
        backupCount=3,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(_FMT, datefmt=_DATE))
    logger.addHandler(fh)

    return logger
