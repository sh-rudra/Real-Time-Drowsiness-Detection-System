"""
main.py
───────
Orchestration only.  No business logic lives here.

Flow
────
  1. Identify driver (if face_recognition available) → load saved thresholds
  2. If no saved thresholds → passive calibration phase
  3. Per-frame: extract features → fuse → alert → render HUD
"""

from __future__ import annotations

import sys
import cv2

from config             import CFG
from logger             import get_logger
from camera_manager     import CameraManager
from face_mesh_module   import FaceMeshDetector
from feature_extraction import calculate_ear, calculate_mar, calculate_pitch
from passive_calibration import PassiveCalibration
from adaptive_fusion    import DrowsinessDetector
from driver_database    import DriverDatabase
from alerts             import alert
import hud

log = get_logger(__name__)


def main() -> None:
    log.info("=== Adaptive Driver Drowsiness System starting ===")

    camera     = CameraManager()
    face_mesh  = FaceMeshDetector()
    detector   = DrowsinessDetector()
    calib      = PassiveCalibration()
    db         = DriverDatabase()

    driver_id:  str | None  = None
    thresholds: dict | None = None
    id_attempted:    bool   = False    # try face-recognition once per session

    try:
        while True:
            ret, frame = camera.read()

            if not ret:
                log.error("Camera feed lost – exiting.")
                break

            # throttled frame: show last frame without running inference
            if frame is None:
                if camera.last_display_frame is not None:
                    cv2.imshow("Driver Monitor", camera.last_display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            h, w = frame.shape[:2]
            face = face_mesh.detect(frame)

            if face is None:
                hud.draw_no_face(frame)
                cv2.imshow("Driver Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            lms = face.landmarks

            # ── features ──────────────────────────────────────────────────────
            ear   = calculate_ear(lms, w, h)
            mar   = calculate_mar(lms, w, h)
            pitch = calculate_pitch(lms, w, h)

            # ── one-shot driver identification ────────────────────────────────
            if not id_attempted:
                id_attempted = True
                try:
                    import face_recognition
                    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    encs = face_recognition.face_encodings(rgb)
                    if encs:
                        driver_id = db.identify_driver(encs[0])
                        if driver_id:
                            saved = PassiveCalibration.load(driver_id)
                            if saved:
                                thresholds = saved
                                log.info(
                                    "Loaded thresholds for %s – skipping calibration.",
                                    driver_id,
                                )
                        else:
                            driver_id = db.register_driver(encs)
                except ImportError:
                    log.info("face_recognition unavailable; skipping driver ID.")

            # ── calibration phase ─────────────────────────────────────────────
            if thresholds is None:
                calib.add_sample(ear, mar, pitch)
                hud.draw_calibrating(frame, calib.progress)
                if calib.is_complete():
                    thresholds = calib.compute_thresholds()
                    if driver_id:
                        calib.save(driver_id, thresholds)
                cv2.imshow("Driver Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            # ── detection phase ───────────────────────────────────────────────
            result = detector.update(ear, mar, pitch, thresholds)

            if result.alert_triggered:
                alert()

            hud.draw_active(frame, result, ear, mar, pitch, driver_id)

            cv2.imshow("Driver Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                log.info("User quit.")
                break

    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    except Exception:
        log.exception("Unhandled exception in main loop.")
        raise
    finally:
        camera.release()
        log.info("=== System shut down cleanly ===")


if __name__ == "__main__":
    main()
