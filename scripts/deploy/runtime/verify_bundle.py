#!/usr/bin/env python3
"""Offline preflight check for a G1 + MID-360S deployment bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch


BUNDLE_ROOT = Path(__file__).resolve().parents[1]
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from runtime.policy_runtime import G1Mid360sRuntime  # noqa: E402


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def synthetic_points(count: int = 4096) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2026)
    elevation = torch.rand(count, generator=generator) * math.radians(59.0) - math.radians(7.0)
    azimuth = torch.rand(count, generator=generator) * (2.0 * math.pi) - math.pi
    distance = torch.rand(count, generator=generator) * 2.5 + 0.3
    horizontal = distance * torch.cos(elevation)
    return torch.stack(
        (
            horizontal * torch.cos(azimuth),
            horizontal * torch.sin(azimuth),
            distance * torch.sin(elevation),
        ),
        dim=-1,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=BUNDLE_ROOT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    bundle = args.bundle.resolve()

    checksums = json.loads((bundle / "checksums.json").read_text(encoding="utf-8"))
    for entry in checksums:
        path = bundle / entry["path"]
        if not path.is_file() or _digest(path) != entry["sha256"]:
            raise RuntimeError(f"Bundle checksum mismatch: {entry['path']}")

    runtime = G1Mid360sRuntime(bundle, device=args.device)
    points = synthetic_points()
    joints = runtime.default_joint_pos.clone()
    for step in range(3):
        output = runtime.step(
            points_sensor=points,
            lidar_pos_world=[0.0, 0.0, 0.75],
            lidar_quat_world_wxyz=[1.0, 0.0, 0.0, 0.0],
            root_pos_world=[0.0, 0.0, 0.70],
            root_quat_world_wxyz=[1.0, 0.0, 0.0, 0.0],
            command=[0.30, 0.0, 0.0],
            base_ang_vel=[0.0, 0.0, 0.0],
            gravity_body=[0.0, 0.0, -1.0],
            linear_velocity_body=[0.30, 0.0, 0.0],
            joint_positions=joints,
            joint_velocities=torch.zeros(29),
        )
        if output["action"].shape != (29,) or output["target_joint_positions"].shape != (29,):
            raise RuntimeError(f"Unexpected action shape at step {step}")
        if output["height_map"].shape != (1, 561):
            raise RuntimeError(f"Unexpected height map shape at step {step}")
        if not all(torch.isfinite(value).all() for value in output.values()):
            raise RuntimeError(f"Non-finite network output at step {step}")
        if bool(
            (
                (output["target_joint_positions"] < runtime.position_lower)
                | (output["target_joint_positions"] > runtime.position_upper)
            ).any()
        ):
            raise RuntimeError(f"Target joint limit violation at step {step}")
    print(
        json.dumps(
            {
                "status": "ok",
                "device": str(runtime.device),
                "source_iteration": runtime.manifest["source_iteration"],
                "steps": 3,
                "action_dim": 29,
                "height_map_dim": 561,
                "ray_dirs_export_error": runtime.manifest["visual"]["export"][
                    "ray_dirs_export_error"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
