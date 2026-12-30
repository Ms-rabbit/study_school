"""Manage a synchronized fixed-camera MuJoCo viewer process on macOS."""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import numpy as np


class FixedCameraProcess:
    """Stream visual state to a second mjpython process over localhost UDP."""

    def __init__(self, qpos: np.ndarray, indicator_rgba: np.ndarray) -> None:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        self.address = ("127.0.0.1", int(probe.getsockname()[1]))
        probe.close()

        executable = Path(sys.executable).with_name("mjpython")
        if not executable.is_file():
            executable = Path(sys.executable)
        script = Path(__file__).resolve().parents[1] / "fixed_camera_process.py"
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.process = subprocess.Popen(
            [str(executable), str(script), "--port", str(self.address[1])]
        )
        self.send(qpos, indicator_rgba)

    def send(self, qpos: np.ndarray, indicator_rgba: np.ndarray) -> None:
        if self.process.poll() is not None:
            return
        packet = np.r_[np.asarray(indicator_rgba, dtype=np.float64),
                       np.asarray(qpos, dtype=np.float64)].tobytes()
        self.socket.sendto(packet, self.address)

    def close(self) -> None:
        self.socket.close()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)

    def __enter__(self) -> "FixedCameraProcess":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
