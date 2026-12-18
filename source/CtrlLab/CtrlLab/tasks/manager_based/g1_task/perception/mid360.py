"""Convert Unitree G1 MID360 point clouds into the Go2 reconstructor layout."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Mid360ProjectorConfig:
    """Fixed spherical layout expected by the imported Go2 checkpoint."""

    n_ch: int = 16
    n_az: int = 224
    vertical_fov: tuple[float, float] = (-45.0, 14.0)
    horizontal_fov: tuple[float, float] = (-180.0, 180.0)
    min_range: float = 0.1
    max_range: float = 2.0


def _sensor_ray_dirs(config: Mid360ProjectorConfig, device, dtype) -> torch.Tensor:
    vertical = torch.deg2rad(
        torch.linspace(config.vertical_fov[0], config.vertical_fov[1], config.n_ch, device=device, dtype=dtype)
    )
    horizontal = torch.deg2rad(
        torch.linspace(
            config.horizontal_fov[0],
            config.horizontal_fov[1],
            config.n_az,
            device=device,
            dtype=dtype,
        )
    )
    elevation, azimuth = torch.meshgrid(vertical, horizontal, indexing="ij")
    return torch.stack(
        (
            torch.cos(elevation) * torch.cos(azimuth),
            torch.cos(elevation) * torch.sin(azimuth),
            torch.sin(elevation),
        ),
        dim=-1,
    )


def points_to_range_image(
    points_sensor: torch.Tensor,
    *,
    config: Mid360ProjectorConfig | None = None,
    ray_dirs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project MID360 XYZ points to a range image and validity mask.

    Args:
        points_sensor: ``(N, 3)`` or ``(B, N, 3)`` points in the MID360 frame.
            Invalid or no-return points may be zero or NaN.
        config: Spherical grid settings. The imported checkpoint uses 16×224.
        ray_dirs: Optional checkpoint ray directions with shape ``(3, n_ch, n_az)``.

    Returns:
        Range and mask tensors with shape ``(B, n_ch*n_az)``.
    """
    if points_sensor.ndim == 2:
        points_sensor = points_sensor.unsqueeze(0)
    if points_sensor.ndim != 3 or points_sensor.shape[-1] != 3:
        raise ValueError(f"points_sensor must be (N,3) or (B,N,3), got {tuple(points_sensor.shape)}")

    if config is None:
        if ray_dirs is None:
            raise ValueError("config or ray_dirs is required")
        config = Mid360ProjectorConfig(n_ch=int(ray_dirs.shape[-2]), n_az=int(ray_dirs.shape[-1]))

    points = points_sensor.to(dtype=torch.float32)
    batch, count = points.shape[:2]
    xyz = points.reshape(batch * count, 3)
    radius = torch.linalg.vector_norm(xyz, dim=-1)
    valid = torch.isfinite(xyz).all(dim=-1) & (radius >= config.min_range) & (radius <= config.max_range)

    elevation = torch.asin((xyz[:, 2] / radius.clamp_min(1.0e-6)).clamp(-1.0, 1.0))
    azimuth = torch.atan2(xyz[:, 1], xyz[:, 0])
    v0, v1 = (torch.deg2rad(torch.tensor(config.vertical_fov, device=points.device))).unbind()
    h0, h1 = torch.deg2rad(torch.tensor(config.horizontal_fov, device=points.device)).unbind()
    vertical_index = torch.round(
        (elevation - v0) / (v1 - v0).clamp_min(1.0e-6) * (config.n_ch - 1)
    ).long()
    azimuth_wrapped = torch.remainder(azimuth - h0, h1 - h0)
    azimuth_index = torch.floor(azimuth_wrapped / (h1 - h0) * config.n_az).long().remainder(config.n_az)
    angular_tolerance = 1.0e-4
    valid &= (elevation >= v0 - angular_tolerance) & (elevation <= v1 + angular_tolerance)
    vertical_index = vertical_index.clamp(0, config.n_ch - 1)
    pixel = vertical_index * config.n_az + azimuth_index

    output_range = torch.full(
        (batch, config.n_ch * config.n_az),
        float("inf"),
        dtype=points.dtype,
        device=points.device,
    )
    flat_range = radius.view(batch * count)
    flat_pixel = pixel + torch.arange(batch, device=points.device).repeat_interleave(count) * (
        config.n_ch * config.n_az
    )
    valid_indices = valid.nonzero(as_tuple=False).squeeze(-1)
    output_range.view(-1).scatter_reduce_(
        0,
        flat_pixel[valid_indices],
        flat_range[valid_indices],
        reduce="amin",
        include_self=True,
    )
    mask = torch.isfinite(output_range)
    output_range = torch.where(mask, output_range, torch.zeros_like(output_range))
    return output_range, mask.to(dtype=points.dtype)


def body_points_to_sensor(
    points_body: torch.Tensor,
    *,
    translation_body: torch.Tensor,
    rotation_body_sensor: torch.Tensor,
) -> torch.Tensor:
    """Transform points from G1 body coordinates into MID360 coordinates.

    ``rotation_body_sensor`` maps sensor vectors to body vectors (body <- sensor).
    """
    relative = points_body - translation_body
    return torch.matmul(relative, rotation_body_sensor)


def complete_underfoot(
    height_map: torch.Tensor,
    hit_mask: torch.Tensor,
    foot_xy_body: torch.Tensor,
    foot_height_body: torch.Tensor,
    *,
    hb_ny: int = 17,
    hb_nx: int = 33,
    hb_res: float = 0.05,
    hb_offset_xy: tuple[float, float] = (0.3, 0.0),
    hb_size: tuple[float, float] = (1.6, 0.8),
    footprint_radius: float = 0.20,
    foot_contact_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fill cells hidden beneath the robot with kinematic support heights.

    MID360 rays cannot see through the pelvis and legs. For each unseen cell in
    the footprint around either foot, use the sole height obtained from G1
    forward kinematics. Observed LiDAR cells are always preserved.
    """
    if height_map.shape[-1] != hb_ny * hb_nx:
        raise ValueError(f"height_map width must be {hb_ny * hb_nx}, got {height_map.shape[-1]}")
    if hit_mask.shape != height_map.shape:
        raise ValueError(f"hit_mask shape {tuple(hit_mask.shape)} != height_map {tuple(height_map.shape)}")

    x_values = torch.linspace(
        -0.5 * hb_size[0] + hb_offset_xy[0],
        0.5 * hb_size[0] + hb_offset_xy[0],
        hb_nx,
        device=height_map.device,
        dtype=height_map.dtype,
    )
    y_values = torch.linspace(
        -0.5 * hb_size[1] + hb_offset_xy[1],
        0.5 * hb_size[1] + hb_offset_xy[1],
        hb_ny,
        device=height_map.device,
        dtype=height_map.dtype,
    )
    grid_y, grid_x = torch.meshgrid(y_values, x_values, indexing="ij")
    grid_xy = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2)

    feet = foot_xy_body.to(height_map.device, dtype=height_map.dtype).reshape(height_map.shape[0], -1, 2)
    heights = foot_height_body.to(height_map.device, dtype=height_map.dtype).reshape(height_map.shape[0], -1)
    if foot_contact_mask is not None:
        contact = foot_contact_mask.to(height_map.device).bool().reshape_as(heights)
        contact_count = contact.sum(dim=1, keepdim=True)
        contact_mean = (heights * contact).sum(dim=1, keepdim=True) / contact_count.clamp_min(1)
        heights = torch.where(contact | (contact_count == 0), heights, contact_mean)
    distance = torch.linalg.vector_norm(grid_xy.unsqueeze(1) - feet.unsqueeze(2), dim=-1)
    nearest = distance.argmin(dim=1)
    underfoot = distance.amin(dim=1) <= float(footprint_radius)
    support = heights.gather(1, nearest)
    seen = hit_mask > 0.5
    fill = underfoot & ~seen
    return torch.where(fill, support, height_map)
