"""
face_mesh_module.py
───────────────────
MediaPipe FaceMesh wrapper.
Returns landmarks AND per-landmark visibility so callers can
decide how reliable each feature is.
"""

from __future__ import annotations
from dataclasses import dataclass

import cv2
import mediapipe as mp

from config import CFG
from logger import get_logger

log = get_logger(__name__)


@dataclass
class FaceResult:
    landmarks: object          # mediapipe NormalizedLandmarkList
    n_landmarks: int


class FaceMeshDetector:

    def __init__(self):
        cfg = CFG.face_mesh
        mp_fm = mp.solutions.face_mesh
        self._mesh = mp_fm.FaceMesh(
            max_num_faces=cfg.max_num_faces,
            refine_landmarks=cfg.refine_landmarks,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        log.info("FaceMesh initialised.")

    def detect(self, frame) -> FaceResult | None:
        """
        Run FaceMesh on a BGR frame.
        Returns FaceResult or None if no face found.
        """
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        lms = results.multi_face_landmarks[0].landmark
        return FaceResult(landmarks=lms, n_landmarks=len(lms))
