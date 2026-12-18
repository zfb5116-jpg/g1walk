"""Self-contained inference for the exported G1 + MID-360S locomotion policy."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch


BUNDLE_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = BUNDLE_ROOT / "runtime" / "vendor"
if str(VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDOR_ROOT))

from g1_task.perception import Mid360TerrainReconstructor  # noqa: E402
from g1_task.perception.profiles import ReconstructorProfile  # noqa: E402

from .foot_kinematics import G1FootKinematics


def _as_tensor(value: Any, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


class G1Mid360sRuntime:
    """Stateful single-robot runtime matching the Isaac Lab inference path."""

    SOLE_OFFSET_M = 0.039

    def __init__(self, bundle_dir: str | Path, device: str = "cuda"):
        self.bundle_dir = Path(bundle_dir).resolve()
        self.device = torch.device(device)
        self.manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        self.joint_names = list(self.manifest["robot"]["joint_names_training_order"])
        self.default_joint_pos = _as_tensor(
            self.manifest["robot"]["default_joint_pos"], self.device
        )
        self.position_lower = _as_tensor(
            self.manifest["robot"]["position_lower_rad"], self.device
        )
        self.position_upper = _as_tensor(
            self.manifest["robot"]["position_upper_rad"], self.device
        )
        self.action_scale = float(self.manifest["policy"]["action_scale"])
        self.height_scale = float(self.manifest["policy"]["height_scale_before_actor"])
        self.history_length = int(self.manifest["policy"]["history_length"])

        actor_path = self.bundle_dir / self.manifest["policy"]["actor_normalized_torchscript"]
        self.actor = torch.jit.load(str(actor_path), map_location=self.device).eval()

        profile_data = self.manifest["visual"]["profile"]
        profile = ReconstructorProfile(
            name=str(profile_data["name"]),
            n_ch=int(profile_data["n_ch"]),
            n_az=int(profile_data["n_az"]),
            n_frames=int(profile_data["n_frames"]),
            proprio_dim=int(profile_data["proprio_dim"]),
            min_range=float(profile_data["min_range_m"]),
            max_range=float(profile_data["max_range_m"]),
            vertical_fov=tuple(float(x) for x in profile_data["vertical_fov_sensor_deg"]),
            horizontal_fov=tuple(float(x) for x in profile_data["horizontal_fov_deg"]),
            gru_hidden_dim=int(profile_data["gru_hidden_dim"]),
            map_feat_dim=int(profile_data["map_feat_dim"]),
            style_ch=int(profile_data["style_ch"]),
            gru_delay_steps=int(profile_data["gru_delay_steps"]),
            use_hb_splat=False,
            use_height_splat=False,
            mount_link=str(profile_data["mount_link"]),
            mount_translation=tuple(float(x) for x in profile_data["mount_translation_m"]),
            mount_rpy=tuple(float(x) for x in profile_data["mount_rpy_rad"]),
            hb_ny=int(profile_data["hb_ny"]),
            hb_nx=int(profile_data["hb_nx"]),
            hb_res=float(profile_data["hb_res_m"]),
            history_size_m=float(profile_data["history_size_m"]),
        )
        visual_checkpoint = self.bundle_dir / self.manifest["visual"]["checkpoint"]
        self.visual = Mid360TerrainReconstructor(
            visual_checkpoint,
            device=self.device,
            profile=profile,
            freeze=True,
        )
        self.visual.model.eval()
        self.foot_kinematics = G1FootKinematics(
            self.bundle_dir / "assets" / "g1_29dof_torsobase_simplified.urdf"
        )
        # visual uses the first 12 entries (the six joints of each leg).
        self.leg_indices = torch.arange(12, device=self.device, dtype=torch.long)
        self.reset()

    def reset(self) -> None:
        self.history = torch.zeros(
            self.history_length, 3 + 3 + 29 + 29 + 29, device=self.device
        )
        self._history_initialized = False
        self.previous_action = torch.zeros(29, device=self.device)
        self._visual_hidden = None
        self.visual.reset()
        self.last_height_map: torch.Tensor | None = None
        self.last_observation: torch.Tensor | None = None

    @staticmethod
    def _normalize_quat_wxyz(quaternion: torch.Tensor) -> torch.Tensor:
        quaternion = quaternion.reshape(1, 4)
        return quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-8)

    def make_observation(
        self,
        *,
        command: Any,
        base_ang_vel: Any,
        gravity_body: Any,
        joint_positions: Any,
        joint_velocities: Any,
        height_map: torch.Tensor,
    ) -> torch.Tensor:
        """Build the post-scale, pre-normalizer Actor observation."""
        command = _as_tensor(command, self.device).reshape(3)
        base_ang_vel = _as_tensor(base_ang_vel, self.device).reshape(3) * 0.2
        gravity_body = _as_tensor(gravity_body, self.device).reshape(3)
        joint_positions = _as_tensor(joint_positions, self.device).reshape(29)
        joint_velocities = _as_tensor(joint_velocities, self.device).reshape(29) * 0.05
        latest = torch.cat(
            (
                base_ang_vel,
                gravity_body,
                joint_positions - self.default_joint_pos,
                joint_velocities,
                self.previous_action,
            )
        )
        if not self._history_initialized:
            # Isaac Lab's CircularBuffer fills the whole window with the first
            # appended frame after reset.
            self.history[:] = latest
            self._history_initialized = True
        else:
            self.history = torch.roll(self.history, shifts=-1, dims=0)
            self.history[-1] = latest
        history_terms = (
            self.history[:, 0:3],
            self.history[:, 3:6],
            self.history[:, 6:35],
            self.history[:, 35:64],
            self.history[:, 64:93],
        )
        proprio_history = torch.cat(
            [term.reshape(-1) for term in history_terms],
            dim=0,
        )
        return torch.cat(
            (
                command,
                proprio_history,
                height_map.reshape(-1) * self.height_scale,
            ),
            dim=0,
        ).reshape(1, -1)

    def step(
        self,
        *,
        points_sensor: Any,
        lidar_pos_world: Any,
        lidar_quat_world_wxyz: Any,
        root_pos_world: Any,
        root_quat_world_wxyz: Any,
        command: Any,
        base_ang_vel: Any,
        gravity_body: Any,
        linear_velocity_body: Any,
        joint_positions: Any,
        joint_velocities: Any,
    ) -> dict[str, torch.Tensor]:
        """Run one 50 Hz control step and return the 29-DoF target."""
        with torch.inference_mode():
            points = _as_tensor(points_sensor, self.device)
            if points.ndim == 2 and points.shape[-1] >= 3:
                points = points[:, :3]
            elif points.ndim == 3 and points.shape[-1] >= 3:
                points = points[0, :, :3]
            else:
                raise ValueError("points_sensor must be (N,3/4) or (1,N,3/4)")

            command = _as_tensor(command, self.device).reshape(1, 3)
            base_ang_vel = _as_tensor(base_ang_vel, self.device).reshape(1, 3)
            gravity_body = _as_tensor(gravity_body, self.device).reshape(1, 3)
            linear_velocity_body = _as_tensor(
                linear_velocity_body, self.device
            ).reshape(1, 3)
            joint_positions = _as_tensor(joint_positions, self.device).reshape(1, 29)
            joint_velocities = _as_tensor(joint_velocities, self.device).reshape(1, 29)

            leg_pos_rel = joint_positions[:, self.leg_indices] - self.default_joint_pos[self.leg_indices]
            leg_vel = joint_velocities[:, self.leg_indices] * 0.05
            leg_last_action = self.previous_action[self.leg_indices].reshape(1, 12)
            visual_proprio = torch.cat(
                (
                    command,
                    base_ang_vel * 0.2,
                    gravity_body,
                    leg_pos_rel,
                    leg_vel,
                    leg_last_action,
                    linear_velocity_body,
                ),
                dim=-1,
            )
            feet_pelvis = self.foot_kinematics.positions_relative_pelvis(
                joint_positions[0], self.joint_names
            ).to(self.device)
            foot_xy = feet_pelvis[:, :2].unsqueeze(0)
            foot_height = (feet_pelvis[:, 2] - self.SOLE_OFFSET_M).unsqueeze(0)

            height_map, hidden = self.visual.infer_from_points(
                points,
                lidar_pos=_as_tensor(lidar_pos_world, self.device).reshape(1, 3),
                lidar_quat=self._normalize_quat_wxyz(
                    _as_tensor(lidar_quat_world_wxyz, self.device)
                ),
                root_pos=_as_tensor(root_pos_world, self.device).reshape(1, 3),
                root_quat=self._normalize_quat_wxyz(
                    _as_tensor(root_quat_world_wxyz, self.device)
                ),
                proprio=visual_proprio,
                hidden=self._visual_hidden,
                origin_b=torch.zeros(1, 3, device=self.device),
                foot_xy_body=foot_xy,
                foot_height_body=foot_height,
                foot_contact_mask=None,
            )
            self._visual_hidden = hidden
            height_map = height_map.reshape(1, 561)
            observation = self.make_observation(
                command=command,
                base_ang_vel=base_ang_vel,
                gravity_body=gravity_body,
                joint_positions=joint_positions,
                joint_velocities=joint_velocities,
                height_map=height_map,
            )
            action = self.actor(observation).reshape(29)
            target = self.default_joint_pos + self.action_scale * action
            target = torch.maximum(torch.minimum(target, self.position_upper), self.position_lower)
            self.previous_action = action
            self.last_height_map = height_map
            self.last_observation = observation
            return {
                "action": action,
                "target_joint_positions": target,
                "height_map": height_map,
            }

