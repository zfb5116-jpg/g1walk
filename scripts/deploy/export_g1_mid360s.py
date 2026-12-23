#!/usr/bin/env python3
"""Export a self-contained G1 + MID-360S deployment bundle.

The exported policy contains only inference-time modules. It does not depend
on Isaac Lab, Critic observations, contact forces, or privileged height maps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import torch


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "source" / "CtrlLab" / "CtrlLab" / "tasks" / "manager_based"
VENDOR_ROOT = ROOT / "vendor"
for path in (SOURCE_ROOT, VENDOR_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from g1_task.perception import Mid360TerrainReconstructor, get_reconstructor_profile  # noqa: E402
from g1_task.perception.profiles import rotate_ray_dirs_to_body  # noqa: E402
from g1_task.networks.lidar_terrain_reconstructor import spherical_ray_dirs  # noqa: E402
from rsl_rl.modules.encoder_actor_g1 import EncoderActorG1  # noqa: E402


ACTOR_OBS_DIM = 1494
ACTION_DIM = 29
HEIGHT_DIM = 561
HISTORY_LENGTH = 10
SDK_JOINT_ORDER = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
G1_JOINT_NAMES = SDK_JOINT_ORDER.copy()
G1_JOINT_NAMES[4], G1_JOINT_NAMES[5] = G1_JOINT_NAMES[5], G1_JOINT_NAMES[4]
G1_JOINT_NAMES[10], G1_JOINT_NAMES[11] = G1_JOINT_NAMES[11], G1_JOINT_NAMES[10]

G1_STANDING_JOINT_POS = {name: 0.0 for name in G1_JOINT_NAMES}
for _side, _roll in (("left", 0.16), ("right", -0.16)):
    G1_STANDING_JOINT_POS.update(
        {
            f"{_side}_hip_pitch_joint": -0.16,
            f"{_side}_knee_joint": 0.32,
            f"{_side}_ankle_pitch_joint": -0.16,
            f"{_side}_shoulder_pitch_joint": 0.35,
            f"{_side}_shoulder_roll_joint": _roll,
            f"{_side}_elbow_joint": 0.87,
        }
    )

ACTUATOR_GAINS = {
    "hip": (88.0, 32.0, 90.0, 2.0),
    "knee": (139.0, 20.0, 140.0, 2.5),
    "ankle": (50.0, 37.0, 20.0, 1.0),
    "waist_yaw": (88.0, 32.0, 90.0, 2.5),
    "waist_pitch_roll": (50.0, 37.0, 60.0, 2.5),
    "arm": (25.0, 37.0, 25.0, 1.0),
    "wrist_pitch_yaw": (5.0, 22.0, 5.0, 0.5),
}


class NormalizedActor(torch.nn.Module):
    """Frozen Actor plus the exact empirical normalizer from the checkpoint."""

    def __init__(
        self,
        actor: torch.nn.Module,
        mean: torch.Tensor,
        std: torch.Tensor,
        eps: float,
        passthrough_last: int,
    ):
        super().__init__()
        self.actor = actor
        self.register_buffer("mean", mean.reshape(1, -1).float())
        self.register_buffer("std", std.reshape(1, -1).float())
        self.eps = float(eps)
        self.passthrough_last = int(passthrough_last)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized = (observation - self.mean) / (self.std + self.eps)
        if self.passthrough_last > 0:
            count = self.passthrough_last
            normalized = torch.cat(
                (normalized[:, :-count], observation[:, -count:]),
                dim=-1,
            )
        return self.actor(normalized)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_actor(checkpoint: dict, output_dir: Path) -> tuple[Path, dict]:
    model_state = checkpoint["model_state_dict"]
    actor = EncoderActorG1(
        num_actor_obs=ACTOR_OBS_DIM,
        num_actions=ACTION_DIM,
        velocity_encoder_hidden_dims=[64, 32],
        contact_encoder_hidden_dims=[256, 128, 64],
        predict_encoder_hidden_dims=[256, 128, 64],
        low_level_net_hidden_dims=[256, 128, 64],
        activation="elu",
        num_latent=64,
        height_scan_latent_dim=64,
        height_scan_encoder_hidden_dims=[256, 128, 64],
        fusion_latent_dim=128,
        use_feet_height_encoder=False,
    )
    actor_state = {
        key[len("actor.") :]: value.detach().cpu()
        for key, value in model_state.items()
        if key.startswith("actor.")
    }
    load_result = actor.load_state_dict(actor_state, strict=True)
    if load_result.missing_keys:
        raise RuntimeError(f"Actor export is incomplete: {load_result.missing_keys}")
    actor.eval()

    normalizer = checkpoint["obs_norm_state_dict"]
    passthrough_last = int(checkpoint.get("obs_norm_passthrough_last", 0))
    if passthrough_last != HEIGHT_DIM:
        raise RuntimeError(
            f"Expected the 561-D reconstructed map to bypass normalization, got {passthrough_last}"
        )
    normalized_actor = NormalizedActor(
        actor,
        normalizer["_mean"],
        normalizer["_std"],
        eps=1.0e-2,
        passthrough_last=passthrough_last,
    ).eval()

    example = torch.randn(4, ACTOR_OBS_DIM)
    with torch.inference_mode():
        expected = normalized_actor(example)
    traced = torch.jit.trace(normalized_actor, example, strict=False, check_trace=False)
    with torch.inference_mode():
        actual = traced(example)
    parity = float((actual - expected).abs().max())
    if not math.isfinite(parity) or parity > 2.0e-5:
        raise RuntimeError(f"TorchScript Actor parity check failed: max error {parity}")

    actor_path = output_dir / "weights" / "actor_normalized.ts.pt"
    actor_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(actor_path))
    metadata = {
        "torchscript_parity_max_abs": parity,
        "parameter_tensor_count": len(actor_state),
        "obs_norm_mean": normalizer["_mean"].reshape(-1).tolist(),
        "obs_norm_std": normalizer["_std"].reshape(-1).tolist(),
        "obs_norm_eps": 1.0e-2,
        "passthrough_last": passthrough_last,
    }
    return actor_path, metadata


def build_visual(checkpoint: dict, visual_checkpoint: Path | None, output_dir: Path) -> tuple[Path, dict]:
    profile = get_reconstructor_profile("mid360s")
    if "visual_reconstructor_state_dict" in checkpoint:
        visual_state = {
            key: value.detach().cpu().clone()
            for key, value in checkpoint["visual_reconstructor_state_dict"].items()
        }
        source = "joint_training_checkpoint"
        source_iteration = int(checkpoint.get("iter", -1))
    elif visual_checkpoint is not None:
        blob = torch.load(visual_checkpoint, map_location="cpu", weights_only=False)
        visual_state = {
            key: value.detach().cpu().clone()
            for key, value in blob.get("model_state_dict", blob).items()
        }
        source = str(visual_checkpoint)
        source_iteration = -1
    else:
        raise RuntimeError(
            "No visual weights in the training checkpoint and no --visual-checkpoint was supplied"
        )

    sensor_ray_dirs = spherical_ray_dirs(
        profile.n_ch,
        profile.n_az,
        vfov=profile.vertical_fov,
        hfov=profile.horizontal_fov,
    ).reshape(3, profile.n_ch, profile.n_az)
    body_ray_dirs = rotate_ray_dirs_to_body(sensor_ray_dirs, profile.mount_rpy)
    exported_ray_dirs = visual_state.get("ray_dirs")
    if exported_ray_dirs is None or tuple(exported_ray_dirs.shape) != tuple(body_ray_dirs.shape):
        raise RuntimeError("Visual checkpoint does not contain the expected MID-360S ray_dirs")
    exported_ray_dirs = exported_ray_dirs.float()
    if torch.allclose(exported_ray_dirs, body_ray_dirs.float(), atol=1.0e-3, rtol=0.0):
        ray_dirs_frame = "torso_link"
    elif torch.allclose(exported_ray_dirs, sensor_ray_dirs.float(), atol=1.0e-3, rtol=0.0):
        visual_state["ray_dirs"] = body_ray_dirs.float()
        ray_dirs_frame = "rotated_to_torso_link_during_export"
    else:
        raise RuntimeError("Visual checkpoint ray directions match neither the sensor nor torso grid")

    visual_payload = {
        "model_state_dict": visual_state,
        "ray_dirs_frame": "torso_link",
        "export_ray_dirs_source": ray_dirs_frame,
        "profile": profile.name,
        "n_ch": profile.n_ch,
        "n_az": profile.n_az,
        "n_frames": profile.n_frames,
        "proprio_dim": profile.proprio_dim,
        "gru_delay_steps": profile.gru_delay_steps,
        "gru_hidden_dim": profile.gru_hidden_dim,
        "map_feat_dim": profile.map_feat_dim,
        "style_ch": profile.style_ch,
        "max_range": profile.max_range,
        "vfov": list(profile.vertical_fov),
        "hfov": list(profile.horizontal_fov),
        "hb_ny": profile.hb_ny,
        "hb_nx": profile.hb_nx,
        "hb_res": profile.hb_res,
        "use_hb_splat": profile.use_hb_splat,
        "use_height_splat": profile.use_height_splat,
        "mount_link": profile.mount_link,
        "mount_translation": list(profile.mount_translation),
        "mount_rpy": list(profile.mount_rpy),
        "history_size_m": profile.history_size_m,
        "source": source,
        "source_iteration": source_iteration,
    }
    visual_path = output_dir / "weights" / "visual_reconstructor.pt"
    visual_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(visual_payload, visual_path)

    # Verify that the exact training wrapper accepts the exported file and that
    # it does not rotate the torso-frame directions a second time.
    verify = Mid360TerrainReconstructor(
        visual_path,
        device="cpu",
        profile=profile,
        freeze=True,
    )
    if not verify.pretrained_load_info["ray_dirs_already_in_body_frame"]:
        raise RuntimeError("Exported visual checkpoint failed the coordinate-frame guard")
    error_once = float((verify.model.ray_dirs - body_ray_dirs).abs().max())
    if error_once > 1.0e-4:
        raise RuntimeError(f"Exported visual ray geometry differs by {error_once}")
    return visual_path, {
        "source": source,
        "source_iteration": source_iteration,
        "ray_dirs_space": "torso_link",
        "ray_dirs_export_error": error_once,
        "parameter_tensor_count": len(visual_state),
    }


def _joint_limits_from_urdf(urdf_path: Path) -> dict[str, tuple[float, float]]:
    root = ElementTree.parse(urdf_path).getroot()
    result: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        if joint.attrib.get("type") != "revolute":
            continue
        limit = joint.find("limit")
        if limit is not None:
            result[joint.attrib["name"]] = (
                float(limit.attrib["lower"]),
                float(limit.attrib["upper"]),
            )
    return result


def _actuator_gain(joint_name: str, field: str) -> float:
    effort, velocity, stiffness, damping = _actuator_values(joint_name)
    return float({"effort": effort, "velocity": velocity, "kp": stiffness, "kd": damping}[field])


def _actuator_limit(joint_name: str, field: str) -> float:
    effort, velocity, stiffness, damping = _actuator_values(joint_name)
    return float({"effort": effort, "velocity": velocity, "kp": stiffness, "kd": damping}[field])


def _actuator_values(joint_name: str) -> tuple[float, float, float, float]:
    if "_hip_" in joint_name:
        return ACTUATOR_GAINS["hip"]
    if "_knee_" in joint_name:
        return ACTUATOR_GAINS["knee"]
    if "_ankle_" in joint_name:
        return ACTUATOR_GAINS["ankle"]
    if joint_name == "waist_yaw_joint":
        return ACTUATOR_GAINS["waist_yaw"]
    if joint_name in ("waist_roll_joint", "waist_pitch_joint"):
        return ACTUATOR_GAINS["waist_pitch_roll"]
    if "_wrist_pitch_" in joint_name or "_wrist_yaw_" in joint_name:
        return ACTUATOR_GAINS["wrist_pitch_yaw"]
    if "_shoulder_" in joint_name or "_elbow_" in joint_name or "_wrist_roll_" in joint_name:
        return ACTUATOR_GAINS["arm"]
    raise KeyError(joint_name)


def build_manifest(
    checkpoint_path: Path,
    checkpoint: dict,
    output_dir: Path,
    actor_metadata: dict,
    visual_metadata: dict,
    motion_scope: str = "flat_ground_low_speed",
    recommended_command_mps: tuple[float, float] = (0.2, 0.5),
) -> dict:
    profile = get_reconstructor_profile("mid360s")
    urdf_path = (
        ROOT
        / "assets"
        / "isaaclab"
        / "unitree_robots"
        / "g1"
        / "urdf"
        / "g1_29dof_torsobase_simplified.urdf"
    )
    limits = _joint_limits_from_urdf(urdf_path)
    sdk_indices = [SDK_JOINT_ORDER.index(name) for name in G1_JOINT_NAMES]

    manifest = {
        "format": "g1-mid360s-deployment",
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "source_iteration": int(checkpoint.get("iter", -1)),
        "control": {
            "policy_rate_hz": 50.0,
            "policy_dt_s": 0.02,
            "pd_command_rate_hz": 200.0,
            "recommended_command_mps": [float(recommended_command_mps[0]), float(recommended_command_mps[1])],
            "motion_scope": str(motion_scope),
        },
        "policy": {
            "observation_dim": ACTOR_OBS_DIM,
            "action_dim": ACTION_DIM,
            "history_length": HISTORY_LENGTH,
            "proprio_term_order": [
                "base_ang_vel*0.2",
                "projected_gravity",
                "joint_pos-default",
                "joint_vel*0.05",
                "last_action",
            ],
            "proprio_history_layout": "term_major_oldest_to_newest",
            "command_dim": 3,
            "command_order": ["vx_mps", "vy_mps", "yaw_rate_rad_s"],
            "height_dim": HEIGHT_DIM,
            "height_grid": [17, 33],
            "height_scale_before_actor": 0.2,
            "height_is_normalizer_passthrough": True,
            "observations_require_noise": False,
            "actor_normalized_torchscript": "weights/actor_normalized.ts.pt",
            "actor_export": actor_metadata,
            "action_scale": 0.25,
            "target_formula": "q_target = default_q + 0.25 * raw_action",
        },
        "robot": {
            "joint_names_training_order": list(G1_JOINT_NAMES),
            "joint_mapping_training_to_sdk": sdk_indices,
            "sdk_joint_order_reference": SDK_JOINT_ORDER,
            "default_joint_pos": [float(G1_STANDING_JOINT_POS[name]) for name in G1_JOINT_NAMES],
            "kp": [_actuator_gain(name, "kp") for name in G1_JOINT_NAMES],
            "kd": [_actuator_gain(name, "kd") for name in G1_JOINT_NAMES],
            "torque_limits_nm": [_actuator_limit(name, "effort") for name in G1_JOINT_NAMES],
            "velocity_limits_rad_s": [_actuator_limit(name, "velocity") for name in G1_JOINT_NAMES],
            "position_lower_rad": [limits[name][0] for name in G1_JOINT_NAMES],
            "position_upper_rad": [limits[name][1] for name in G1_JOINT_NAMES],
        },
        "visual": {
            "checkpoint": "weights/visual_reconstructor.pt",
            "export": visual_metadata,
            "profile": {
                "name": profile.name,
                "n_ch": profile.n_ch,
                "n_az": profile.n_az,
                "n_frames": profile.n_frames,
                "proprio_dim": profile.proprio_dim,
                "min_range_m": profile.min_range,
                "max_range_m": profile.max_range,
                "vertical_fov_sensor_deg": list(profile.vertical_fov),
                "horizontal_fov_deg": list(profile.horizontal_fov),
                "gru_hidden_dim": profile.gru_hidden_dim,
                "map_feat_dim": profile.map_feat_dim,
                "style_ch": profile.style_ch,
                "gru_delay_steps": profile.gru_delay_steps,
                "gru_delay_s": profile.gru_delay_steps * 0.02,
                "hb_ny": profile.hb_ny,
                "hb_nx": profile.hb_nx,
                "hb_res_m": profile.hb_res,
                "history_size_m": profile.history_size_m,
                "mount_link": profile.mount_link,
                "mount_translation_m": list(profile.mount_translation),
                "mount_rpy_rad": list(profile.mount_rpy),
            },
            "points_input_frame": "raw_mid360_sensor_frame_xyz",
            "lidar_pose_convention": {
                "position_world": "torso_link_origin_world + R(torso_quat_world) @ mount_translation",
                "quaternion_world_wxyz": "torso_link_world_quaternion",
                "ray_origin_in_lidar_frame": [0.0, 0.0, 0.0],
            },
            "visual_proprio_layout": {
                "range": [0, 3],
                "command": [0, 3],
                "base_ang_vel_scaled": [3, 6],
                "gravity_body": [6, 9],
                "leg_joint_pos_rel": [9, 21],
                "leg_joint_vel_scaled": [21, 33],
                "leg_last_action": [33, 45],
                "base_linear_velocity_body": [45, 48],
            },
            "world_pose_required": [
                "pelvis_position_world",
                "pelvis_quat_world_wxyz",
                "torso_quat_world_wxyz",
            ],
        },
        "runtime": {
            "module": "runtime/policy_runtime.py",
            "unitree_adapter": "runtime/unitree_g1.py",
            "entrypoint": "runtime/run_unitree_g1.py",
            "preflight_verifier": "runtime/verify_bundle.py",
            "required_robot_inputs": [
                "raw_mid360_points_xyz",
                "pelvis_and_torso_world_poses",
                "body_angular_velocity",
                "gravity_in_body_frame",
                "29_joint_positions",
                "29_joint_velocities",
                "body_linear_velocity",
            ],
            "foot_kinematics": "computed_from_bundled_urdf",
        },
    }
    return manifest


def copy_runtime(output_dir: Path) -> None:
    runtime_source = ROOT / "scripts" / "deploy" / "runtime"
    runtime_output = output_dir / "runtime"
    runtime_output.mkdir(parents=True, exist_ok=True)
    for name in (
        "policy_runtime.py",
        "unitree_g1.py",
        "foot_kinematics.py",
        "run_unitree_g1.py",
        "verify_bundle.py",
        "README_DEPLOY.md",
    ):
        shutil.copy2(runtime_source / name, runtime_output / name if name != "README_DEPLOY.md" else output_dir / "README.md")
    (runtime_output / "__init__.py").write_text(
        '"""Self-contained G1 + MID-360S deployment runtime."""\n',
        encoding="utf-8",
    )

    # Keep only the inference-only model files in the deployment bundle.
    g1_pkg = output_dir / "runtime" / "vendor" / "g1_task"
    for relative in (
        "networks/lidar_terrain_reconstructor.py",
        "networks/terrain_reconstructor.py",
        "perception/mid360.py",
        "perception/underfoot.py",
        "perception/profiles.py",
        "perception/lidar_reconstructor.py",
    ):
        source = (
            SOURCE_ROOT
            / "g1_task"
            / relative
        )
        target = g1_pkg / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (g1_pkg / "__init__.py").write_text(
        '"""Inference-only G1 perception modules bundled for deployment."""\n',
        encoding="utf-8",
    )
    (g1_pkg / "networks" / "__init__.py").write_text(
        "from .lidar_terrain_reconstructor import LidarTerrainReconstructor\n"
        "__all__ = ['LidarTerrainReconstructor']\n",
        encoding="utf-8",
    )
    (g1_pkg / "perception" / "__init__.py").write_text(
        "from .lidar_reconstructor import Mid360TerrainReconstructor\n"
        "from .profiles import get_reconstructor_profile\n"
        "__all__ = ['Mid360TerrainReconstructor', 'get_reconstructor_profile']\n",
        encoding="utf-8",
    )

    urdf_source = (
        ROOT
        / "assets"
        / "isaaclab"
        / "unitree_robots"
        / "g1"
        / "urdf"
        / "g1_29dof_torsobase_simplified.urdf"
    )
    urdf_target = output_dir / "assets" / "g1_29dof_torsobase_simplified.urdf"
    urdf_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(urdf_source, urdf_target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--visual-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--motion-scope", type=str, default="flat_ground_low_speed")
    parser.add_argument(
        "--command-range",
        type=float,
        nargs=2,
        default=(0.2, 0.5),
        metavar=("MIN_VX", "MAX_VX"),
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor_path, actor_metadata = build_actor(checkpoint, output_dir)
    visual_path, visual_metadata = build_visual(
        checkpoint, args.visual_checkpoint, output_dir
    )
    manifest = build_manifest(
        args.checkpoint.resolve(),
        checkpoint,
        output_dir,
        actor_metadata,
        visual_metadata,
        motion_scope=args.motion_scope,
        recommended_command_mps=tuple(args.command_range),
    )
    copy_runtime(output_dir)

    # A compact combined state file is kept for auditing and future converters.
    combined = {
        "actor_mean": checkpoint["obs_norm_state_dict"]["_mean"],
        "actor_std": checkpoint["obs_norm_state_dict"]["_std"],
        "actor_eps": 1.0e-2,
        "actor_passthrough_last": int(checkpoint.get("obs_norm_passthrough_last", 0)),
        "manifest": manifest,
    }
    torch.save(combined, output_dir / "weights" / "policy_bundle.pt")
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    files = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            files.append(
                {
                    "path": str(path.relative_to(output_dir)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    (output_dir / "checksums.json").write_text(
        json.dumps(files, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[deploy] exported {output_dir}")
    print(f"[deploy] checkpoint iteration: {manifest['source_iteration']}")
    print(f"[deploy] actor: {actor_path.relative_to(output_dir)}")
    print(f"[deploy] visual: {visual_path.relative_to(output_dir)}")
    print(
        "[deploy] actor parity:",
        actor_metadata["torchscript_parity_max_abs"],
        "visual ray error:",
        visual_metadata["ray_dirs_export_error"],
    )


if __name__ == "__main__":
    main()
