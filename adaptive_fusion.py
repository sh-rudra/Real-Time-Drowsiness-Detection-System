"""
adaptive_fusion.py
──────────────────
DrowsinessDetector - research-grounded scoring engine.

Scoring methodology
───────────────────
Each feature uses a sigmoid centred on its calibrated threshold, with
steepness = 1/eps where eps is the population standard deviation of that
feature during alert state (from published studies). This means:

  score = 0.5   when feature is exactly AT threshold
  score → 1.0   when feature is 2 std-devs past threshold (clearly drowsy)
  score → 0.0   when feature is 2 std-devs away from threshold (clearly alert)

Research basis for eps values (hardened into config):
  ear_eps   = 0.020  (Soukupova & Cech 2016: SD of EAR in alert drivers)
  mar_eps   = 0.060  (Abtahi 2011: SD of MAR during normal speech)
  pitch_eps = 3.0 deg (Maggioni 2019: SD of head pitch during alert driving)

PERCLOS integration
───────────────────
The consecutive-frame counter maps directly to PERCLOS (Dinges & Grace 1998):
  alert_frames=10 at process_every_n=2, camera=30fps → ~0.67 s
  PERCLOS criterion: P80 > 30% of a 1-second window = drowsy
  Our gate: score > threshold for 67% of a 1-second window = alert fires

Adaptive weights
────────────────
Weights adjust based on signal variance. High-variance signal = unreliable
(e.g. sunglasses partially blocking EAR, noisy pitch from head movement).
EAR weight is clamped so closed eyes always dominate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from config import CFG
from logger import get_logger

log = get_logger(__name__)


@dataclass
class FrameResult:
    score:           float
    ear_score:       float
    mar_score:       float
    pitch_score:     float
    consecutive:     int
    alert_triggered: bool
    weights:         dict[str, float]
    # raw feature values echoed back for HUD display
    ear:             float = 0.0
    mar:             float = 0.0
    pitch:           float = 0.0


class DrowsinessDetector:

    def __init__(self):
        cfg = CFG.detector
        cal = CFG.calibration

        self._weights = {
            "ear":   cfg.weight_ear,
            "mar":   cfg.weight_mar,
            "pitch": cfg.weight_pitch,
        }
        self._threshold    = cfg.alert_threshold
        self._alert_frames = cfg.alert_frames
        self._alpha        = cfg.ema_alpha
        self._hist_len     = cfg.adaptive_history

        # Research-calibrated sigmoid steepness values
        self._eps = {
            "ear":   cal.ear_eps,    # 0.020 — Soukupova & Cech 2016
            "mar":   cal.mar_eps,    # 0.060 — Abtahi 2011
            "pitch": cal.pitch_eps,  # 3.0 deg — Maggioni 2019
        }

        self._ema         = 0.0
        self._consecutive = 0
        self._alerted     = False

        self._history: dict[str, deque] = {
            k: deque(maxlen=self._hist_len) for k in self._weights
        }

    # ── scoring ───────────────────────────────────────────────────────────────

    def _sigmoid(self, value: float, threshold: float,
                 above: bool, feature: str) -> float:
        """
        Research-calibrated sigmoid score.
        eps is the population std-dev of the feature during alert state,
        so the sigmoid transitions over a physiologically meaningful range.
        """
        eps = self._eps[feature]
        delta = (value - threshold) / eps if above else (threshold - value) / eps
        return float(1.0 / (1.0 + np.exp(-delta * 3.0)))

    # ── adaptive weights ──────────────────────────────────────────────────────

    def _update_weights(self) -> None:
        """
        Down-weight features with high score variance (noisy / occluded).
        EAR weight is hard-clamped: weight_ear >= alert_threshold + 0.05
        This guarantees closed eyes ALWAYS clear the alert threshold alone.
        """
        variances  = {k: float(np.var(v)) for k, v in self._history.items()}
        total_inv  = sum(1.0 / (v + 1e-6) for v in variances.values())

        if total_inv > 0:
            for k in self._weights:
                target = (1.0 / (variances[k] + 1e-6)) / total_inv
                # Blend slowly: 95% old + 5% new to prevent sudden jumps
                self._weights[k] = 0.95 * self._weights[k] + 0.05 * target

        # Hard clamp: EAR weight can never drop below threshold + safety margin
        ear_min = self._threshold + 0.05
        if self._weights["ear"] < ear_min:
            deficit = ear_min - self._weights["ear"]
            self._weights["ear"] = ear_min
            other = self._weights["mar"] + self._weights["pitch"]
            if other > 0:
                self._weights["mar"]   -= deficit * (self._weights["mar"]   / other)
                self._weights["pitch"] -= deficit * (self._weights["pitch"] / other)
            self._weights["mar"]   = max(0.05, self._weights["mar"])
            self._weights["pitch"] = max(0.05, self._weights["pitch"])

    # ── main update ───────────────────────────────────────────────────────────

    def update(
        self,
        ear:        float,
        mar:        float,
        pitch:      float | None,
        thresholds: dict[str, float],
    ) -> FrameResult:
        """
        Process one frame. Returns FrameResult.
        alert_triggered fires only on the RISING EDGE of a drowsy episode
        (one trigger per episode, not every frame).
        """
        # ── per-feature soft scores ───────────────────────────────────────────
        s_ear   = self._sigmoid(ear,   thresholds["ear"],   above=False, feature="ear")
        s_mar   = self._sigmoid(mar,   thresholds["mar"],   above=True,  feature="mar")
        s_pitch = (
            self._sigmoid(pitch, thresholds["pitch"], above=True, feature="pitch")
            if pitch is not None else 0.0
        )

        # ── update variance history for adaptive weights ───────────────────────
        self._history["ear"].append(s_ear)
        self._history["mar"].append(s_mar)
        self._history["pitch"].append(s_pitch)
        self._update_weights()

        # ── weighted fusion ───────────────────────────────────────────────────
        raw = (
            s_ear   * self._weights["ear"]
            + s_mar   * self._weights["mar"]
            + s_pitch * self._weights["pitch"]
        )

        # ── EMA smoothing (PERCLOS-aligned temporal integration) ──────────────
        self._ema = self._alpha * raw + (1.0 - self._alpha) * self._ema

        # ── consecutive-frame gate (maps to PERCLOS criterion) ────────────────
        if self._ema >= self._threshold:
            self._consecutive += 1
        else:
            self._consecutive = 0
            self._alerted     = False   # reset: ready for next episode

        triggered = (
            self._consecutive >= self._alert_frames
            and not self._alerted
        )
        if triggered:
            self._alerted = True
            log.warning(
                "DROWSINESS ALERT | score=%.3f  consec=%d  "
                "EAR=%.3f(s=%.2f) MAR=%.3f(s=%.2f) Pitch=%s(s=%.2f) "
                "weights=EAR:%.2f MAR:%.2f Pitch:%.2f",
                self._ema, self._consecutive,
                ear, s_ear, mar, s_mar,
                f"{pitch:.1f}" if pitch is not None else "N/A", s_pitch,
                self._weights["ear"], self._weights["mar"], self._weights["pitch"],
            )

        return FrameResult(
            score=self._ema,
            ear_score=s_ear,
            mar_score=s_mar,
            pitch_score=s_pitch,
            consecutive=self._consecutive,
            alert_triggered=triggered,
            weights=dict(self._weights),
            ear=ear,
            mar=mar,
            pitch=pitch if pitch is not None else 0.0,
        )

    @property
    def score(self) -> float:
        return self._ema

    @property
    def consecutive(self) -> int:
        return self._consecutive
