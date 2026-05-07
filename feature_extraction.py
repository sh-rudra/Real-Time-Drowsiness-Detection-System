"""
feature_extraction.py
─────────────────────
EAR  – Eye Aspect Ratio   (both eyes averaged)
MAR  – Mouth Aspect Ratio
Pitch – real head-pitch angle via solvePnP (degrees, +ve = nodding down)

All functions accept a MediaPipe landmark list and frame dimensions.
They return float values or None if estimation fails.
"""

from __future__ import annotations

import numpy as np
import cv2

from logger import get_logger

log = get_logger(__name__)

# ── MediaPipe 468-point landmark indices ─────────────────────────────────────
_LEFT_EYE  = [33,  160, 158, 133, 153, 144]
_RIGHT_EYE = [362, 385, 387, 263, 373, 380]

_MOUTH_TOP    = 13
_MOUTH_BOTTOM = 14
_MOUTH_LEFT   = 78
_MOUTH_RIGHT  = 308

# Canonical 3-D face model for solvePnP (arbitrary scale, units irrelevant)
_MODEL_3D = np.array([
    (  0.0,    0.0,    0.0),   # nose tip        – idx 1
    (  0.0, -330.0,  -65.0),   # chin            – idx 152
    (-225.0,  170.0, -135.0),  # left eye corner – idx 33
    ( 225.0,  170.0, -135.0),  # right eye corner– idx 263
    (-150.0, -150.0, -125.0),  # mouth left      – idx 78
    ( 150.0, -150.0, -125.0),  # mouth right     – idx 308
], dtype=np.float64)

_MODEL_IDX = [1, 152, 33, 263, 78, 308]


# ── helpers ───────────────────────────────────────────────────────────────────

def _pt(lms, idx: int, w: int, h: int) -> tuple[float, float]:
    return lms[idx].x * w, lms[idx].y * h


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def _single_eye_ear(lms, indices: list[int], w: int, h: int) -> float:
    pts = [_pt(lms, i, w, h) for i in indices]
    vert = _dist(pts[1], pts[5]) + _dist(pts[2], pts[4])
    horiz = 2.0 * _dist(pts[0], pts[3])
    return vert / horiz if horiz > 1e-6 else 0.0


# ── public API ────────────────────────────────────────────────────────────────

def calculate_ear(lms, w: int, h: int) -> float:
    """Average EAR across both eyes – robust to partial occlusion of one eye."""
    left  = _single_eye_ear(lms, _LEFT_EYE,  w, h)
    right = _single_eye_ear(lms, _RIGHT_EYE, w, h)
    return (left + right) / 2.0


def calculate_mar(lms, w: int, h: int) -> float:
    """Mouth Aspect Ratio: vertical gap / horizontal width."""
    top   = _pt(lms, _MOUTH_TOP,    w, h)
    bot   = _pt(lms, _MOUTH_BOTTOM, w, h)
    left  = _pt(lms, _MOUTH_LEFT,   w, h)
    right = _pt(lms, _MOUTH_RIGHT,  w, h)
    horiz = _dist(left, right)
    return _dist(top, bot) / horiz if horiz > 1e-6 else 0.0


def calculate_pitch(lms, w: int, h: int) -> float | None:
    """
    Head pitch in degrees via solvePnP.
    Positive = head nodding forward/down (drowsy indicator).
    Returns None when pose estimation fails.
    """
    image_pts = np.array(
        [_pt(lms, i, w, h) for i in _MODEL_IDX],
        dtype=np.float64,
    )

    focal  = float(w)
    cam_mt = np.array(
        [[focal, 0, w / 2],
         [0, focal, h / 2],
         [0,     0,     1]],
        dtype=np.float64,
    )

    ok, rvec, _ = cv2.solvePnP(
        _MODEL_3D, image_pts, cam_mt,
        np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        log.debug("solvePnP failed for this frame.")
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    pitch_deg = float(np.degrees(np.arcsin(-rmat[2, 0])))
    return pitch_deg
