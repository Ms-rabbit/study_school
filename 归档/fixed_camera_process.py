#!/usr/bin/env python3
"""Render the live Demo 1.3 state in a second, fixed-camera process."""

from __future__ import annotations

import argparse
import socket
import time

import mujoco
import mujoco.viewer
import numpy as np

from bimanual_cube import BimanualCubeSimulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", args.port))
    sock.settimeout(10.0)

    sim = BimanualCubeSimulation(seed=0)
    expected_values = 4 + sim.model.nq
    packet, _ = sock.recvfrom(expected_values * 8)
    sock.setblocking(False)
    last_packet = time.monotonic()
    camera_id = mujoco.mj_name2id(
        sim.model, mujoco.mjtObj.mjOBJ_CAMERA, "camera_environment"
    )

    with mujoco.viewer.launch_passive(
        sim.model, sim.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = camera_id
        while viewer.is_running():
            latest = packet
            while True:
                try:
                    latest, _ = sock.recvfrom(expected_values * 8)
                    last_packet = time.monotonic()
                except BlockingIOError:
                    break
            values = np.frombuffer(latest, dtype=np.float64)
            if values.size == expected_values:
                sim.model.geom_rgba[sim.indicator_id] = values[:4]
                sim.data.qpos[:] = values[4:]
                mujoco.mj_forward(sim.model, sim.data)
                viewer.sync()
            if time.monotonic() - last_packet > 3.0:
                break
            time.sleep(1 / 120)
    sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
