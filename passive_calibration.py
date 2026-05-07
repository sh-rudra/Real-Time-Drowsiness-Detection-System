"""
passive_calibration.py
──────────────────────
Collects alert-state baseline samples, then derives personalised thresholds
anchored to published research floors.

Research basis
──────────────
EAR  threshold = max(0.20,  person_baseline × 0.75)
                 └─ NHTSA PERCLOS floor (never higher)
MAR  threshold = max(0.50,  person_baseline × 1.50)
                 └─ Abtahi (2011) yawn onset floor
Pitch threshold = max(10.0, person_baseline + 8.0)
                 └─ Hasan & Bhaumik (2014) nod onset floor

The max() ensures that even outlier baselines (very open eyes, naturally
wide mouth, head-down posture) are bounded by values the research community
has validated on real drowsy drivers.
"""

from __future__ import annotations

import json
import os

import numpy as np

from config import CFG
from logger import get_logger

log = get_logger(__name__)


class PassiveCalibration:

    def __init__(self):
        cfg = CFG.calibration
        self._required = cfg.required_samples
        self._ear:   list[float] = []
        self._mar:   list[float] = []
        self._pitch: list[float] = []

    # ── data collection ───────────────────────────────────────────────────────

    def add_sample(self, ear: float, mar: float, pitch: float | None) -> None:
        if pitch is None:
            return
        self._ear.append(ear)
        self._mar.append(mar)
        self._pitch.append(pitch)

    @property
    def progress(self) -> int:
        return min(100, int(len(self._ear) / self._required * 100))

    def is_complete(self) -> bool:
        return len(self._ear) >= self._required

    # ── robust statistics ─────────────────────────────────────────────────────

    @staticmethod
    def _robust_mean(values: list[float]) -> float:
        """Mean after IQR outlier removal (removes blinks/yawns from baseline)."""
        arr = np.asarray(values, dtype=np.float64)
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        mask = (arr >= q1 - 1.5 * iqr) & (arr <= q3 + 1.5 * iqr)
        clean = arr[mask]
        return float(clean.mean()) if len(clean) > 0 else float(arr.mean())

    # ── threshold computation ─────────────────────────────────────────────────

    def compute_thresholds(self) -> dict[str, float]:
        """
        Derive per-person thresholds, clamped to research-validated floors.

        Formula per feature:
          EAR   threshold = max(ear_floor,   baseline × ear_factor)
          MAR   threshold = max(mar_floor,   baseline × mar_factor)
          Pitch threshold = max(pitch_floor, baseline + pitch_margin)

        The max() is the key: if a person's computed threshold would be
        lower than what the research says real drowsy drivers reach, we
        use the research floor instead. This prevents over-sensitivity.
        """
        cfg = CFG.calibration

        ear_base   = self._robust_mean(self._ear)
        mar_base   = self._robust_mean(self._mar)
        pitch_base = self._robust_mean(self._pitch)

        ear_thresh   = max(cfg.ear_floor,   ear_base   * cfg.ear_factor)
        mar_thresh   = max(cfg.mar_floor,   mar_base   * cfg.mar_factor)
        pitch_thresh = max(cfg.pitch_floor, pitch_base + cfg.pitch_margin)

        thresholds = {
            "ear":         ear_thresh,
            "mar":         mar_thresh,
            "pitch":       pitch_thresh,
            # Store baselines so the detector can use them for context
            "ear_baseline":   ear_base,
            "mar_baseline":   mar_base,
            "pitch_baseline": pitch_base,
        }

        log.info(
            "Thresholds computed | "
            "EAR: baseline=%.3f → thresh=%.3f (floor %.2f) | "
            "MAR: baseline=%.3f → thresh=%.3f (floor %.2f) | "
            "Pitch: baseline=%.1f → thresh=%.1f deg (floor %.1f)",
            ear_base,   ear_thresh,   cfg.ear_floor,
            mar_base,   mar_thresh,   cfg.mar_floor,
            pitch_base, pitch_thresh, cfg.pitch_floor,
        )
        return thresholds

    # ── persistence ───────────────────────────────────────────────────────────

    @staticmethod
    def _path(driver_id: str) -> str:
        return os.path.join(CFG.driver_dir, driver_id, "thresholds.json")

    def save(self, driver_id: str, thresholds: dict) -> None:
        path = self._path(driver_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(thresholds, fh, indent=2)
        log.info("Thresholds saved for driver '%s'.", driver_id)

    @classmethod
    def load(cls, driver_id: str) -> dict[str, float] | None:
        path = cls._path(driver_id)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        log.info("Loaded thresholds for driver '%s': %s", driver_id, data)
        return data
