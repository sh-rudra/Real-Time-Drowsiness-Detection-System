"""
alerts.py
─────────
Drowsiness alert system.
  • Cross-platform audio (Windows beep, macOS afplay, Linux pygame/bell).
  • Runs in a background thread – never blocks the camera loop.
  • Cooldown prevents repeated triggering on every frame.
"""

from __future__ import annotations

import sys
import threading
import time

from config import CFG
from logger import get_logger

log = get_logger(__name__)

_last_alert: float = 0.0
_lock = threading.Lock()


def alert() -> None:
    """
    Trigger one drowsiness alert.
    Safe to call every frame – internally rate-limited by cooldown.
    """
    global _last_alert
    now = time.monotonic()

    with _lock:
        if now - _last_alert < CFG.alert.cooldown_sec:
            return
        _last_alert = now

    log.warning("DROWSINESS ALERT fired.")
    threading.Thread(target=_play, daemon=True).start()


def _play() -> None:
    try:
        if sys.platform == "win32":
            _play_windows()
        elif sys.platform == "darwin":
            _play_macos()
        else:
            _play_linux()
    except Exception as exc:
        log.error("Alert audio error: %s", exc)


def _play_windows() -> None:
    import winsound
    cfg = CFG.alert
    for _ in range(3):
        winsound.Beep(cfg.beep_freq_hz, cfg.beep_dur_ms)
        time.sleep(0.1)


def _play_macos() -> None:
    import subprocess
    subprocess.run(
        ["afplay", "/System/Library/Sounds/Sosumi.aiff"],
        check=False,
    )


def _play_linux() -> None:
    try:
        import pygame
        import numpy as np

        pygame.mixer.init(frequency=22050)
        sr  = 22050
        dur = 0.40
        t   = np.linspace(0, dur, int(sr * dur), endpoint=False)
        wave = (np.sin(2 * np.pi * CFG.alert.beep_freq_hz * t) * 32767).astype(
            np.int16
        )
        stereo = np.column_stack([wave, wave])
        sound  = pygame.sndarray.make_sound(stereo)
        sound.play()
        time.sleep(dur + 0.1)
        pygame.mixer.quit()
    except Exception:
        log.debug("pygame unavailable – using terminal bell.")
        print("\a\a\a", end="", flush=True)
