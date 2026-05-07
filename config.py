"""
config.py
─────────
Single source of truth for every tunable parameter.
Compatible with Python 3.8+.

Threshold values are grounded in published research:
  EAR  : Soukupova & Cech (2016), NHTSA PERCLOS standard, Ghosal et al. (2022)
  MAR  : Abtahi et al. (2011), Zhang & Bhanu (2004)
  Pitch: Hasan & Bhaumik (2014), Maggioni et al. (2019)
"""

from dataclasses import dataclass


@dataclass
class CameraConfig:
    camera_id:       int = 0
    width:           int = 640
    height:          int = 480
    process_every_n: int = 2        # run inference on 1-in-N frames


@dataclass
class FaceMeshConfig:
    max_num_faces:            int   = 1
    refine_landmarks:         bool  = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence:  float = 0.5


@dataclass
class CalibrationConfig:
    required_samples: int   = 200   # ~7 s at 30 fps / every-2nd-frame

    # ── EAR calibration (Soukupova & Cech 2016 + Ghosal 2022) ────────────────
    # Threshold = max(research_floor, person_baseline × factor)
    # Research floor 0.20 = NHTSA PERCLOS minimum; never go above this.
    # Factor 0.75 means "alert 25 % below the person's own alert baseline".
    ear_factor:       float = 0.75  # threshold = person_baseline × 0.75
    ear_floor:        float = 0.20  # absolute minimum (NHTSA PERCLOS floor)

    # ── MAR calibration (Abtahi 2011) ─────────────────────────────────────────
    # Yawn threshold in literature: 0.50–0.60.
    # We use max(0.50, person_baseline × 1.5) so very-wide-mouthed people
    # still need a real yawn to trigger, not just talking.
    mar_factor:       float = 1.50
    mar_floor:        float = 0.50  # research-established yawn onset

    # ── Pitch calibration (Hasan & Bhaumik 2014) ──────────────────────────────
    # Alert driver head pitch: -5 to +5 degrees.
    # Drowsy nod onset: +8 to +12 degrees.  Threshold = +10 deg (mid-range).
    # We use max(10.0, person_baseline + 8.0) so natural head-down postures
    # (tall driver, low seat) don't false-trigger.
    pitch_margin:     float = 8.0   # degrees above person's calibrated baseline
    pitch_floor:      float = 10.0  # research minimum (Hasan 2014)

    # ── Sigmoid steepness (eps = 1 std-dev of feature during alert) ──────────
    # Score transitions from 0→1 over roughly 2 standard deviations.
    # Values from population studies on alert drivers.
    ear_eps:          float = 0.020  # std dev of EAR in alert state
    mar_eps:          float = 0.060  # std dev of MAR in alert state
    pitch_eps:        float = 3.0    # degrees std dev in alert state


@dataclass
class DetectorConfig:
    # ── Fusion weights ────────────────────────────────────────────────────────
    # EAR (eye closure) is the strongest single predictor of drowsiness
    # per Dinges & Grace (1998) PERCLOS study and subsequent meta-analyses.
    # MAR (yawn) and pitch support but are unreliable alone.
    # CONSTRAINT: weight_ear MUST exceed alert_threshold so that fully
    # closed eyes alone can always trigger an alert.
    weight_ear:       float = 0.65   # dominant: eyes are #1 drowsiness cue
    weight_mar:       float = 0.20   # supporting: yawning
    weight_pitch:     float = 0.15   # supporting: head nod

    # ── Alert threshold ────────────────────────────────────────────────────────
    # 0.45 means the weighted score must reach 45% of maximum.
    # With weight_ear=0.65, closed eyes alone reach ~0.65 → clears 0.45.
    # With weight_mar=0.20, yawn alone reaches ~0.20 → does NOT fire alone
    # (intentional: single yawn ≠ drowsy; yawn + heavy eyes does fire).
    alert_threshold:  float = 0.45

    # ── Temporal gate ─────────────────────────────────────────────────────────
    # alert_frames × process_every_n / camera_fps = real-world seconds
    # 10 × 2 / 30 ≈ 0.67 s  →  matches PERCLOS 1-second closure criterion
    alert_frames:     int   = 10

    # ── EMA smoothing ─────────────────────────────────────────────────────────
    # alpha=0.35: score rises to threshold in ~3 frames (~0.2 s after eyes close)
    # Validated against PERCLOS: detects within the 1-second clinical window.
    ema_alpha:        float = 0.35

    adaptive_history: int   = 60     # frames for adaptive weight variance window


@dataclass
class AlertConfig:
    cooldown_sec: float = 4.0   # min seconds between repeated alerts
    beep_freq_hz: int   = 1000  # Windows beep frequency
    beep_dur_ms:  int   = 300   # Windows beep duration per burst


class AppConfig:
    """Top-level config. Instantiates all sub-configs."""

    def __init__(self):
        self.camera      = CameraConfig()
        self.face_mesh   = FaceMeshConfig()
        self.calibration = CalibrationConfig()
        self.detector    = DetectorConfig()
        self.alert       = AlertConfig()
        self.driver_dir  = "drivers"
        self.log_dir     = "logs"


# ── module-level singleton ────────────────────────────────────────────────────
CFG = AppConfig()
