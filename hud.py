"""
hud.py
──────
All OpenCV overlay rendering in one place.
main.py calls draw_hud() and never touches cv2.putText directly.
"""

from __future__ import annotations
import cv2
import numpy as np
from adaptive_fusion import FrameResult


# ── colour palette ────────────────────────────────────────────────────────────
_OK      = (50,  200,  50)
_WARN    = (0,   165, 255)
_DANGER  = (0,     0, 255)
_NEUTRAL = (200, 200, 200)
_DARK    = (20,   20,  20)
_WHITE   = (255, 255, 255)
_GREEN   = (0,   220, 100)

_FONT   = cv2.FONT_HERSHEY_SIMPLEX
_FONT_B = cv2.FONT_HERSHEY_DUPLEX


def _score_colour(score: float):
    if score < 0.4:
        return _OK
    if score < 0.6:
        return _WARN
    return _DANGER


def _alpha_rect(frame, x1, y1, x2, y2, colour, alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _bar(frame, label: str, norm_val: float, x: int, y: int, colour, width=180):
    """Labelled progress bar at pixel position (x, y)."""
    fill = int(np.clip(norm_val, 0.0, 1.0) * width)
    cv2.rectangle(frame, (x, y), (x + width, y + 14), (60, 60, 60), -1)
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + 14), colour, -1)
    cv2.putText(frame, f"{label}: {norm_val:.2f}",
                (x + width + 6, y + 12), _FONT, 0.42, _NEUTRAL, 1, cv2.LINE_AA)


# ── public API ────────────────────────────────────────────────────────────────

def draw_calibrating(frame, progress: int) -> None:
    h, w = frame.shape[:2]
    _alpha_rect(frame, 0, 0, w, 70, _DARK, alpha=0.5)
    cv2.putText(frame, f"Calibrating driver profile...  {progress}%",
                (10, 30), _FONT_B, 0.72, _GREEN, 1, cv2.LINE_AA)
    bar_w = int((w - 20) * progress / 100)
    cv2.rectangle(frame, (10, 45), (10 + bar_w, 58), _GREEN, -1)
    cv2.rectangle(frame, (10, 45), (w - 10,     58), _NEUTRAL, 1)


def draw_no_face(frame) -> None:
    h, w = frame.shape[:2]
    _alpha_rect(frame, 0, 0, w, 50, _DARK, alpha=0.5)
    cv2.putText(frame, "No face detected", (10, 33),
                _FONT, 0.75, _WARN, 2, cv2.LINE_AA)


def draw_active(
    frame,
    result: FrameResult,
    ear: float,
    mar: float,
    pitch: float | None,
    driver_id: str | None,
) -> None:
    h, w = frame.shape[:2]

    # ── top info panel ────────────────────────────────────────────────────────
    panel_h = 100
    _alpha_rect(frame, 0, 0, w, panel_h, _DARK, alpha=0.5)

    sc = result.score
    sc_col = _score_colour(sc)

    _bar(frame, "Drowsiness",    sc,               10,  8,  sc_col)
    _bar(frame, "EAR (open)",    np.clip(ear, 0, 1), 10, 28, _OK)
    _bar(frame, "MAR (mouth)",   np.clip(mar, 0, 1), 10, 48, (180, 100, 255))
    if pitch is not None:
        norm_p = np.clip(abs(pitch) / 40.0, 0.0, 1.0)
        _bar(frame, "Pitch",     norm_p,             10, 68, (100, 200, 255))

    # driver label top-right
    label = driver_id or "Unknown driver"
    cv2.putText(frame, label, (w - 200, 22),
                _FONT, 0.55, _NEUTRAL, 1, cv2.LINE_AA)

    # weights (small, bottom-right corner of panel)
    wt = result.weights
    wt_str = (f"w: EAR={wt['ear']:.2f}  "
              f"MAR={wt['mar']:.2f}  "
              f"Pitch={wt['pitch']:.2f}")
    cv2.putText(frame, wt_str, (10, panel_h - 5),
                _FONT, 0.38, (130, 130, 130), 1, cv2.LINE_AA)

    # ── alert banner (bottom) ─────────────────────────────────────────────────
    if result.consecutive >= 1:
        severity = min(result.consecutive / 15.0, 1.0)
        banner_col = (
            int(200 * severity),
            int(50  * (1 - severity)),
            int(50  * (1 - severity)),
        )[::-1]   # BGR
        _alpha_rect(frame, 0, h - 55, w, h, (0, 0, int(180 * severity)), alpha=0.7)
        cv2.putText(
            frame,
            f"DROWSY WARNING  ({result.consecutive} frames)",
            (10, h - 18),
            _FONT_B, 0.78, _WHITE, 2, cv2.LINE_AA,
        )
