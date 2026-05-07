# Contributing

Thank you for your interest in contributing.

## Setting up for development

```bash
git clone https://github.com/YOUR_USERNAME/drowsiness-detection.git
cd drowsiness-detection

python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS / Linux

pip install -r requirements-core.txt
```

## How to contribute

1. **Fork** the repository on GitHub
2. **Create a branch** for your change: `git checkout -b feature/your-feature-name`
3. **Make your changes** — one logical change per PR
4. **Test** that `python main.py` still runs and detects correctly
5. **Open a Pull Request** with a clear description of what changed and why

## Areas where contributions are welcome

- **New features** — PERCLOS rolling-window score, blink rate counter, distraction detection (phone, looking away)
- **Platform support** — Raspberry Pi camera, IP camera stream, Android via ADB
- **Accuracy improvements** — better solvePnP 3D model points, infrared camera support
- **UI** — fullscreen dashboard, data logging to CSV, session replay
- **Tests** — unit tests for `feature_extraction.py` and `adaptive_fusion.py`

## Code style

- Follow the existing file structure — each module has one responsibility
- All tunable numbers go in `config.py`, never hardcoded in logic files
- Every public function should have a one-line docstring
- Log with `get_logger(__name__)` — do not use `print()` in production paths

## Reporting bugs

Open a GitHub Issue and include:
- Your OS and Python version (`python --version`)
- The full error traceback
- What you expected vs what happened
