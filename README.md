# Adaptive Driver Drowsiness Detection System

Real-time drowsiness detection using a standard webcam. No special hardware required.

Detects eye closure, yawning, and head nodding using MediaPipe FaceMesh and triggers
an audio alert when sustained drowsiness is detected. Thresholds are automatically
calibrated to each driver and grounded in peer-reviewed research values.

---

## Demo

```
Camera opens → 7-second calibration → live HUD with drowsiness score → audio alert
```

The HUD shows:

```
┌─────────────────────────────────────────────────────────────┐
│ Drowsiness ████████░░░░░░░░░░░░  0.61                       │
│ EAR (open) ████████████████░░░░  0.28   Unknown driver      │
│ MAR (mouth)███░░░░░░░░░░░░░░░░░  0.09                       │
│ Pitch      ████░░░░░░░░░░░░░░░░  3.2°                       │
│ EAR=0.183  MAR=0.041  Pitch=8.3°  score=0.621  consec=7/10  │
│ w: EAR=0.65  MAR=0.20  Pitch=0.15                           │
├─────────────────────────────────────────────────────────────┤
│                  ⚠  DROWSY WARNING  (10 frames)              │
└─────────────────────────────────────────────────────────────┘
```

---

## How it works

### 3 features extracted per frame

| Feature | What it measures | Research source |
|---|---|---|
| **EAR** — Eye Aspect Ratio | How open the eyes are (both eyes averaged) | Soukupová & Čech, 2016 |
| **MAR** — Mouth Aspect Ratio | Yawn detection via mouth opening | Abtahi et al., 2011 |
| **Pitch** — Head angle | Forward head nod in degrees via solvePnP | Hasan & Bhaumik, 2014 |

### Research-grounded thresholds

Thresholds are personalised per driver but **clamped to research floors** so no
individual calibration can produce a threshold that real research says doesn't
correspond to drowsiness:

| Feature | Person threshold formula | Research floor | Source |
|---|---|---|---|
| EAR | `max(0.20, baseline × 0.75)` | 0.20 (NHTSA PERCLOS) | Soukupová & Čech 2016 |
| MAR | `max(0.50, baseline × 1.50)` | 0.50 (yawn onset) | Abtahi et al. 2011 |
| Pitch | `max(10°, baseline + 8°)` | 10° (nod onset) | Hasan & Bhaumik 2014 |

### Detection pipeline

```
Camera frame (every 2nd frame processed)
    │
    ▼
MediaPipe FaceMesh  →  468 landmarks
    │
    ├── EAR  (both eyes averaged)
    ├── MAR  (mouth opening ratio)
    └── Pitch (solvePnP head angle, degrees)
         │
         ▼
    Sigmoid soft scoring
    (score 0→1 using population std-dev as scale, Soukupová & Čech 2016)
         │
         ▼
    Adaptive weighted fusion
    EAR×0.65 + MAR×0.20 + Pitch×0.15
    (weights auto-adjust if a signal is noisy/occluded)
         │
         ▼
    Exponential moving average  (α = 0.35)
         │
         ▼
    Consecutive-frame gate  (10 frames ≈ 0.67 s)
    Aligns with PERCLOS criterion — Dinges & Grace, 1998
         │
         ▼
    Edge-triggered alert  (fires once per drowsy episode)
    4-second cooldown before re-arming
         │
         ▼
    Audio buzzer  +  HUD warning banner
```

---

## Requirements

- Python **3.8 or newer**
- A **webcam** (built-in or USB)
- Windows, macOS, or Linux

---

## Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/drowsiness-detection.git
cd drowsiness-detection
```

### Step 2 — Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install core dependencies

```bash
pip install -r requirements-core.txt
```

### Step 4 — (Optional) Install driver identification

This enables the system to recognise returning drivers and skip re-calibration.
Requires a C++ compiler (Visual Studio Build Tools on Windows, Xcode CLT on macOS).

```bash
pip install -r requirements-optional.txt
```

> **Windows users:** Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
> and select **Desktop development with C++** before running this step.

---

## Running

```bash
python main.py
```

### What to expect

1. A window opens showing your webcam feed
2. A green progress bar fills over ~7 seconds — **sit normally, look ahead**
3. After calibration, the HUD activates with live bars
4. **Close your eyes for ~1 second** → the red warning banner appears and the buzzer sounds
5. Press **`Q`** to quit

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `Camera could not be opened` | Wrong camera index | Change `camera_id = 0` to `1` in `config.py` |
| Black screen / no window | Another app using camera | Close Teams, Zoom, OBS etc. |
| `ModuleNotFoundError: mediapipe` | Dependency missing | `pip install mediapipe` |
| No audio on alert | pygame not installed | `pip install pygame` (Linux only) |
| Alert never triggers | Calibration captured drowsy frames | Delete `drivers/` folder and re-run to recalibrate |
| False alerts too frequent | Lighting too dark | Improve lighting; increase `alert_frames` in `config.py` |
| `TypeError: unsupported operand \|` | Python < 3.10 | Upgrade Python or ensure `from __future__ import annotations` is at top of each file |

---

## Configuration

All parameters are in `config.py`. You never need to edit any other file to tune behaviour.

```python
# config.py — key settings

class CameraConfig:
    camera_id       = 0     # change to 1, 2 etc. if wrong camera opens
    process_every_n = 2     # process 1 in N frames (lower = more CPU)

class CalibrationConfig:
    required_samples = 200  # increase for more stable calibration (~7 s default)
    ear_floor        = 0.20 # NHTSA PERCLOS floor — do not lower this
    mar_floor        = 0.50 # research yawn onset — do not lower this
    pitch_floor      = 10.0 # research nod onset (degrees) — do not lower this

class DetectorConfig:
    alert_threshold  = 0.45 # lower = more sensitive, higher = less sensitive
    alert_frames     = 10   # frames above threshold before alert fires (~0.67 s)
    ema_alpha        = 0.35 # higher = faster response, lower = smoother
```

### Sensitivity guide

| You want | Change |
|---|---|
| Alert fires faster | Lower `alert_frames` to `7` |
| Fewer false alarms | Raise `alert_threshold` to `0.50` |
| More sensitive to tired eyes | Lower `ear_floor` to `0.18` |
| More sensitive to yawning | Lower `mar_floor` to `0.45` |

---

## Project structure

```
drowsiness-detection/
│
├── main.py                 ← entry point, orchestration only
├── config.py               ← ALL tunable parameters in one place
├── logger.py               ← rotating file + colour console logging
├── camera_manager.py       ← cross-platform camera, frame throttle
├── face_mesh_module.py     ← MediaPipe FaceMesh wrapper
├── feature_extraction.py   ← EAR (both eyes), MAR, solvePnP pitch angle
├── passive_calibration.py  ← per-driver baseline, IQR filtering, JSON persistence
├── adaptive_fusion.py      ← sigmoid scoring, EMA, temporal gate, adaptive weights
├── driver_database.py      ← face-recognition driver profiles (optional)
├── hud.py                  ← all OpenCV overlay rendering
├── alerts.py               ← cross-platform audio alert with cooldown
│
├── drivers/                ← created at runtime, stores per-driver profiles
├── logs/                   ← created at runtime, rotating log files
│
├── requirements-core.txt
├── requirements-optional.txt
└── README.md
```

---

## Research references

| Reference | Used for |
|---|---|
| Soukupová, T. & Čech, J. (2016). *Real-time eye blink detection using facial landmarks.* CVWW. | EAR formula, alert threshold 0.25, std-dev 0.02 |
| Dinges, D.F. & Grace, R. (1998). *PERCLOS: A valid psychophysiological measure of alertness as assessed by psychomotor vigilance.* FHWA-MCRT-98-006. | PERCLOS standard, temporal gate design |
| Abtahi, S. et al. (2011). *Yawning detection using embedded smart cameras.* ICDSC. | MAR yawn threshold 0.50, std-dev 0.06 |
| Hasan, M. & Bhaumik, B. (2014). *A real time system for drowsiness detection by analysis of head pose.* ICCNT. | Pitch alert threshold 10°, nod onset range |
| Maggioni, S. et al. (2019). *An unsupervised algorithm for drowsiness detection using eye gaze and head pose.* Sensors. | Pitch std-dev 3.0°, adaptive fusion rationale |
| Ghosal, S. et al. (2022). *Drowsiness detection using MediaPipe FaceMesh landmarks.* IJERT. | MediaPipe-specific EAR calibration, threshold 0.21 |
| Zhang, Y. & Bhanu, B. (2004). *Mouth region detection.* ICPR. | MAR formula validation |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

MIT License — see [LICENSE](LICENSE) for details.
