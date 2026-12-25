"""Network and preprocessing profiles for Go2 MID360 and G1 MID-360S."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReconstructorProfile:
    name: str
    n_ch: int
    n_az: int
    n_frames: int
    proprio_dim: int
    min_range: float
    max_range: float
    vertical_fov: tuple[float, float]
    horizontal_fov: tuple[float, float]
    gru_hidden_dim: int
    map_feat_dim: int
    style_ch: int
    gru_delay_steps: int
    use_hb_splat: bool
    use_height_splat: bool
    mount_link: str
    mount_translation: tuple[float, float, float]
    mount_rpy: tuple[float, float, float]
    hb_ny: int
    hb_nx: int
    hb_res: float
    history_size_m: float


GO2_MID360_PROFILE = ReconstructorProfile(
    name="mid360",
    n_ch=16,
    n_az=224,
    n_frames=4,
    proprio_dim=48,
    min_range=0.1,
    max_range=2.0,
    vertical_fov=(-45.0, 14.0),
    horizontal_fov=(-180.0, 180.0),
    gru_hidden_dim=256,
    map_feat_dim=128,
    style_ch=32,
    gru_delay_steps=75,
    use_hb_splat=False,
    use_height_splat=True,
    mount_link="pelvis",
    mount_translation=(0.0, 0.0, 0.16),
    mount_rpy=(0.0, 0.0, 0.0),
    hb_ny=17,
    hb_nx=33,
    hb_res=0.05,
    history_size_m=4.0,
)


def g1_mid360s_profile(
    *,
    max_range: float = 3.0,
    vertical_fov: tuple[float, float] = (-7.0, 52.0),
    control_dt: float = 0.02,
    lidar_delay_s: float = 1.5,
) -> ReconstructorProfile:
    """G1 + MID-360S profile with calibrated FOV and range.

    ``vertical_fov`` is in the MID-360S sensor frame. The official G1 head
    mount transform is applied afterwards: translation
    ``(0.0002835, 0.00003, 0.41618)`` on ``torso_link`` with
    ``rpy=(0, 3.101, 3.1415)``. Override the sensor-frame FOV with
    ``G1_MID360S_VFOV_MIN/MAX`` when using measured calibration.
    """
    if not 3.0 <= float(max_range) <= 4.0:
        raise ValueError(f"MID-360S test range must be in [3, 4] m, got {max_range}")
    delay_s = max(0.0, float(lidar_delay_s))
    delay_steps = int(round(delay_s / float(control_dt)))
    return ReconstructorProfile(
        name="mid360s",
        n_ch=32,
        n_az=448,
        n_frames=4,
        proprio_dim=48,
        min_range=0.1,
        max_range=float(max_range),
        vertical_fov=(float(vertical_fov[0]), float(vertical_fov[1])),
        horizontal_fov=(-180.0, 180.0),
        gru_hidden_dim=256,
        map_feat_dim=128,
        style_ch=32,
        gru_delay_steps=delay_steps,
        use_hb_splat=False,
        use_height_splat=False,
        mount_link="torso_link",
        mount_translation=(0.0002835, 0.00003, 0.41618),
        mount_rpy=(0.0, 3.101, 3.1415),
        hb_ny=17,
        hb_nx=33,
        hb_res=0.05,
        history_size_m=6.4,
    )


def get_reconstructor_profile(name: str) -> ReconstructorProfile:
    name = name.lower()
    if name == "mid360":
        return GO2_MID360_PROFILE
    if name != "mid360s":
        raise ValueError(f"Unknown reconstructor profile {name!r}; expected 'mid360' or 'mid360s'")
    vfov_min = float(os.environ.get("G1_MID360S_VFOV_MIN", "-7.0"))
    vfov_max = float(os.environ.get("G1_MID360S_VFOV_MAX", "52.0"))
    max_range = float(os.environ.get("G1_MID360S_MAX_RANGE", "3.0"))
    control_dt = float(os.environ.get("G1_MID360S_CONTROL_DT", "0.02"))
    delay_s = float(os.environ.get("G1_MID360S_LIDAR_DELAY_S", "1.5"))
    if vfov_min >= vfov_max:
        raise ValueError(f"MID-360S vertical FOV must be ordered, got {vfov_min}..{vfov_max}")
    return g1_mid360s_profile(
        max_range=max_range,
        vertical_fov=(vfov_min, vfov_max),
        control_dt=control_dt,
        lidar_delay_s=delay_s,
    )


def rotate_ray_dirs_to_body(
    ray_dirs: torch.Tensor,
    mount_rpy: tuple[float, float, float],
) -> torch.Tensor:
    """Rotate ``(3,n_ch,n_az)`` sensor-frame directions into the parent link frame."""
    roll, pitch, yaw = (float(value) for value in mount_rpy)
    if max(abs(roll), abs(pitch), abs(yaw)) < 1.0e-8:
        return ray_dirs
    cr, sr = torch.cos(torch.tensor(roll, dtype=ray_dirs.dtype)), torch.sin(torch.tensor(roll, dtype=ray_dirs.dtype))
    cp, sp = torch.cos(torch.tensor(pitch, dtype=ray_dirs.dtype)), torch.sin(torch.tensor(pitch, dtype=ray_dirs.dtype))
    cy, sy = torch.cos(torch.tensor(yaw, dtype=ray_dirs.dtype)), torch.sin(torch.tensor(yaw, dtype=ray_dirs.dtype))
    rot_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=ray_dirs.dtype)
    rot_y = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=ray_dirs.dtype)
    rot_z = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=ray_dirs.dtype)
    rotation = rot_z @ rot_y @ rot_x
    vectors = ray_dirs.reshape(3, -1).transpose(0, 1)
    rotated = vectors @ rotation.transpose(0, 1)
    return rotated.transpose(0, 1).reshape_as(ray_dirs)
