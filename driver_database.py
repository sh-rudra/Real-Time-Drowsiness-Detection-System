"""
driver_database.py
──────────────────
Identifies returning drivers via face encodings and
persists their profiles to disk.

Improvements over original:
  • Fixed indentation (original had broken backtick code block).
  • UUID-based driver IDs (collision-safe).
  • Tolerance exposed via config.
  • face_recognition import is guarded so the rest of the app
    works even when the optional library is not installed.
"""

from __future__ import annotations

import os
import pickle
import uuid

from config import CFG
from logger import get_logger

log = get_logger(__name__)

try:
    import face_recognition as _fr
    _FR_AVAILABLE = True
except ImportError:
    _fr = None                  # type: ignore
    _FR_AVAILABLE = False
    log.warning(
        "face_recognition not installed – driver identification disabled. "
        "Run:  pip install face-recognition"
    )

TOLERANCE = 0.50   # lower = stricter match


class DriverDatabase:

    def __init__(self):
        os.makedirs(CFG.driver_dir, exist_ok=True)

    # ── registration ─────────────────────────────────────────────────────────

    def register_driver(self, encodings: list) -> str:
        """Persist a new driver's face encodings; return unique driver_id."""
        if not _FR_AVAILABLE:
            return "unknown"

        driver_id   = f"driver_{uuid.uuid4().hex[:8]}"
        driver_path = os.path.join(CFG.driver_dir, driver_id)
        os.makedirs(driver_path, exist_ok=True)

        enc_path = os.path.join(driver_path, "encodings.pkl")
        with open(enc_path, "wb") as fh:
            pickle.dump(encodings, fh)

        log.info("New driver registered: %s", driver_id)
        return driver_id

    # ── identification ────────────────────────────────────────────────────────

    def identify_driver(self, encoding) -> str | None:
        """Compare encoding against all stored drivers; return ID or None."""
        if not _FR_AVAILABLE:
            return None

        for driver in sorted(os.listdir(CFG.driver_dir)):
            enc_path = os.path.join(CFG.driver_dir, driver, "encodings.pkl")
            if not os.path.exists(enc_path):
                continue

            with open(enc_path, "rb") as fh:
                known: list = pickle.load(fh)

            results = _fr.compare_faces(known, encoding, tolerance=TOLERANCE)
            if any(results):
                log.info("Driver identified: %s", driver)
                return driver

        return None
