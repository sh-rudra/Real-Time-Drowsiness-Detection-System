"""
camera_manager.py
─────────────────
Cross-platform camera wrapper.
  • Auto-fallback across OS-specific backends.
  • Configurable resolution and processing throttle.
  • Minimal latency via CAP_PROP_BUFFERSIZE=1.
"""
from __future__ import annotations

import sys
from typing import Optional, Tuple
import numpy as np
import cv2

from config import CFG
from logger import get_logger

log = get_logger(__name__)


class CameraManager:

    def __init__(self):
        self._frame_count = 0
        self._last_display_frame = None
        self.cap = self._open(
            CFG.camera.camera_id,
            CFG.camera.width,
            CFG.camera.height,
        )

    # ── internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _backends() -> list:
        if sys.platform == "win32":
            return [cv2.CAP_MSMF, cv2.CAP_DSHOW, None]
        if sys.platform == "darwin":
            return [cv2.CAP_AVFOUNDATION, None]
        return [cv2.CAP_V4L2, None]

    def _open(self, camera_id: int, w: int, h: int) -> cv2.VideoCapture:
        for backend in self._backends():
            cap = (
                cv2.VideoCapture(camera_id, backend)
                if backend is not None
                else cv2.VideoCapture(camera_id)
            )
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
                log.info("Camera opened  id=%d  backend=%s  res=%dx%d",
                         camera_id, backend or "default", w, h)
                return cap
            cap.release()
        raise RuntimeError(
            f"Could not open camera id={camera_id} on any backend."
        )

    # ── public API ────────────────────────────────────────────────────────────

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Returns (ok, frame_or_None).
        frame is None on throttled frames — caller should skip inference
        but may still display self.last_display_frame.
        """
        ret, frame = self.cap.read()
        if not ret:
            log.error("Camera read failed.")
            return False, None

        if frame is not None:
            self._last_display_frame = frame

        self._frame_count += 1
        if self._frame_count % CFG.camera.process_every_n != 0:
            return True, None   # throttled

        return True, frame

    @property
    def last_display_frame(self) -> Optional[np.ndarray]:
        return self._last_display_frame

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
        log.info("Camera released.")
