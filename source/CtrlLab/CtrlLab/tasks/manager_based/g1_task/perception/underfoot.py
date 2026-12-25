"""Rolling 3D world-frame elevation map used to fill the LiDAR blind zone under G1."""

from __future__ import annotations

import torch


class UnderfootHistoryMap:
    """Per-environment world XY elevation map (meters in world Z), queried in yaw frame.

    Stores true world-frame terrain height ``z_w`` (m) at 5 cm resolution across
    a rolling window centered on the robot's pelvis XY (e.g., 6.4 x 6.4 m for
    MID-360S 3 m range). Querying converts world Z directly into the Isaac Lab
    ``height_scanner`` convention: ``clamp(pelvis_z - terrain_z - 0.5, -1, 1)``.
    """

    def __init__(
        self,
        *,
        resolution: float = 0.05,
        size: float = 6.4,
        device: str | torch.device = "cuda",
    ):
        self.resolution = float(resolution)
        self.cells = int(round(float(size) / self.resolution)) + 1
        self.device = torch.device(device)
        self.height_w: torch.Tensor | None = None
        self.origin_cell: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if self.height_w is None:
            return
        if env_ids is None:
            self.height_w.fill_(float("-inf"))
            self.origin_cell = None
            return
        ids = env_ids.long().view(-1)
        if ids.numel() == 0:
            return
        self.height_w[ids] = float("-inf")
        if self.origin_cell is not None:
            self.origin_cell[ids] = 0

    def _ensure(self, batch: int) -> None:
        if self.height_w is None or self.height_w.shape[0] != batch:
            self.height_w = torch.full(
                (batch, self.cells, self.cells),
                float("-inf"),
                device=self.device,
                dtype=torch.float32,
            )
            self.origin_cell = None

    def _shift(self, root_xy: torch.Tensor) -> None:
        assert self.height_w is not None
        root_cell = torch.floor(root_xy / self.resolution + 0.5).long()
        new_origin = root_cell - self.cells // 2
        if self.origin_cell is None:
            self.origin_cell = new_origin
            return
        delta = new_origin - self.origin_cell
        if not bool(torch.any(delta)):
            return

        rows = torch.arange(self.cells, device=self.device).view(1, -1, 1)
        cols = torch.arange(self.cells, device=self.device).view(1, 1, -1)
        # World cell wx = new_origin + new_idx = old_origin + old_idx -> old_idx = new_idx + delta.
        source_y = rows + delta[:, 1].view(-1, 1, 1)
        source_x = cols + delta[:, 0].view(-1, 1, 1)
        inside = (
            (source_y >= 0)
            & (source_y < self.cells)
            & (source_x >= 0)
            & (source_x < self.cells)
        )
        source_flat = (
            source_y.clamp(0, self.cells - 1) * self.cells + source_x.clamp(0, self.cells - 1)
        ).view(self.height_w.shape[0], -1)
        shifted = torch.gather(
            self.height_w.view(self.height_w.shape[0], -1), 1, source_flat
        ).view_as(self.height_w)
        self.height_w = torch.where(inside, shifted, torch.full_like(shifted, float("-inf")))
        self.origin_cell = new_origin

    @staticmethod
    def _yaw_rotate(xy: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        w, x, y, z = quat.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cos_yaw = torch.cos(yaw).view(-1, 1)
        sin_yaw = torch.sin(yaw).view(-1, 1)
        return torch.stack(
            (
                cos_yaw * xy[..., 0] - sin_yaw * xy[..., 1],
                sin_yaw * xy[..., 0] + cos_yaw * xy[..., 1],
            ),
            dim=-1,
        )

    def _current_grid_world_xy(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        *,
        hb_x0: float,
        hb_y0: float,
        hb_nx: int,
        hb_ny: int,
    ) -> torch.Tensor:
        batch = root_pos.shape[0]
        x = hb_x0 + self.resolution * torch.arange(hb_nx, device=self.device, dtype=torch.float32)
        y = hb_y0 + self.resolution * torch.arange(hb_ny, device=self.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        body_xy = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2).expand(batch, -1, -1)
        world_xy = self._yaw_rotate(body_xy, root_quat) + root_pos[:, :2].unsqueeze(1)
        return world_xy

    def update_from_points_w(
        self,
        points_w: torch.Tensor,
        valid_mask: torch.Tensor,
        root_pos: torch.Tensor,
        *,
        min_z_rel: float = -1.80,
        max_z_rel: float = 0.60,
        self_clear_radius: float = 0.22,
        ema_alpha: float = 0.50,
    ) -> None:
        """Splat valid 3D world-frame LiDAR hit points into the rolling world elevation map.

        Within a single frame, each 5 cm cell keeps the highest return (``amax``)
        so vertical stair risers never pull down the upper tread height. Across
        frames, seen cells are blended with EMA to suppress real-robot range noise.
        """
        batch = int(root_pos.shape[0])
        self._ensure(batch)
        self._shift(root_pos[:, :2])
        assert self.height_w is not None and self.origin_cell is not None

        pts = points_w.to(device=self.device, dtype=torch.float32)
        valid = valid_mask.to(device=self.device)
        if valid.dtype != torch.bool:
            valid = valid > 0.5
        valid = valid & torch.isfinite(pts).all(dim=-1)

        rel_xy = pts[..., :2] - root_pos[:, :2].unsqueeze(1)
        rel_z = pts[..., 2] - root_pos[:, 2:3]
        valid = (
            valid
            & (rel_z >= float(min_z_rel))
            & (rel_z <= float(max_z_rel))
            & ((rel_xy[..., 0] ** 2 + rel_xy[..., 1] ** 2) >= float(self_clear_radius) ** 2)
        )

        cell = torch.floor(pts[..., :2] / self.resolution + 0.5).long() - self.origin_cell.unsqueeze(1)
        valid = (
            valid
            & (cell[..., 0] >= 0)
            & (cell[..., 0] < self.cells)
            & (cell[..., 1] >= 0)
            & (cell[..., 1] < self.cells)
        )
        flat_cell = (
            cell[..., 1].clamp(0, self.cells - 1) * self.cells + cell[..., 0].clamp(0, self.cells - 1)
        )

        neg_inf = -1.0e4
        frame_z = torch.full((batch, self.cells * self.cells), neg_inf, device=self.device, dtype=torch.float32)
        z_vals = torch.where(valid, pts[..., 2], torch.full_like(pts[..., 2], neg_inf))
        frame_z.scatter_reduce_(1, flat_cell, z_vals, reduce="amax", include_self=True)

        has_hit = frame_z > -1.0e3
        flat_map = self.height_w.view(batch, -1)
        old_valid = torch.isfinite(flat_map)
        blended = (1.0 - float(ema_alpha)) * flat_map + float(ema_alpha) * frame_z
        updated = torch.where(old_valid, blended, frame_z)
        self.height_w = torch.where(has_hit, updated, flat_map).view_as(self.height_w)

    def query_height_scan(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        *,
        hb_x0: float,
        hb_y0: float,
        hb_nx: int,
        hb_ny: int,
        height_offset: float = 0.5,
        clip: tuple[float, float] = (-1.0, 1.0),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Query the 17x33 yaw-aligned map in exact ``height_scanner`` convention.

        Returns ``(height_scan, valid)`` of shape ``(B, hb_ny * hb_nx)``, where
        ``height_scan = clamp(pelvis_z - terrain_z - 0.5, -1.0, 1.0)``.
        """
        batch = int(root_pos.shape[0])
        self._ensure(batch)
        self._shift(root_pos[:, :2])
        assert self.height_w is not None and self.origin_cell is not None

        world_xy = self._current_grid_world_xy(
            root_pos, root_quat, hb_x0=hb_x0, hb_y0=hb_y0, hb_nx=hb_nx, hb_ny=hb_ny
        )
        cell = torch.floor(world_xy / self.resolution + 0.5).long() - self.origin_cell.unsqueeze(1)
        inside = (
            (cell[..., 0] >= 0)
            & (cell[..., 0] < self.cells)
            & (cell[..., 1] >= 0)
            & (cell[..., 1] < self.cells)
        )
        flat_cell = (
            cell[..., 1].clamp(0, self.cells - 1) * self.cells + cell[..., 0].clamp(0, self.cells - 1)
        )
        world_z = torch.gather(self.height_w.view(batch, -1), 1, flat_cell)
        valid = inside & torch.isfinite(world_z)
        safe_world_z = torch.where(valid, world_z, torch.zeros_like(world_z))
        height_scan = (root_pos[:, 2:3] - safe_world_z - float(height_offset)).clamp(
            float(clip[0]), float(clip[1])
        )
        return height_scan, valid

    def update(
        self,
        height_scan: torch.Tensor,
        hit_mask: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        *,
        hb_x0: float,
        hb_y0: float,
        hb_nx: int,
        hb_ny: int,
        height_offset: float = 0.5,
    ) -> None:
        """Legacy helper: insert visible ``height_scanner`` cells into world Z map."""
        batch = int(root_pos.shape[0])
        self._ensure(batch)
        self._shift(root_pos[:, :2])
        assert self.height_w is not None and self.origin_cell is not None
        world_xy = self._current_grid_world_xy(
            root_pos, root_quat, hb_x0=hb_x0, hb_y0=hb_y0, hb_nx=hb_nx, hb_ny=hb_ny
        )
        cell = torch.floor(world_xy / self.resolution + 0.5).long() - self.origin_cell.unsqueeze(1)
        valid = (hit_mask > 0.5) & (cell[..., 0] >= 0) & (cell[..., 0] < self.cells)
        valid &= (cell[..., 1] >= 0) & (cell[..., 1] < self.cells)
        flat_cell = cell[..., 1].clamp(0, self.cells - 1) * self.cells + cell[..., 0].clamp(0, self.cells - 1)
        # Invert height_scan = pelvis_z - terrain_z - height_offset -> terrain_z = pelvis_z - height_scan - height_offset.
        world_z = root_pos[:, 2:3] - height_scan.reshape(batch, -1) - float(height_offset)
        self.height_w.view(batch, -1).scatter_reduce_(
            1,
            flat_cell,
            torch.where(valid, world_z, torch.full_like(world_z, float("-inf"))),
            reduce="amax",
            include_self=True,
        )

    def query_body_height(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        *,
        hb_x0: float,
        hb_y0: float,
        hb_nx: int,
        hb_ny: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Legacy alias returning ``height_scanner`` convention ``(pelvis_z - terrain_z - 0.5)``."""
        return self.query_height_scan(
            root_pos, root_quat, hb_x0=hb_x0, hb_y0=hb_y0, hb_nx=hb_nx, hb_ny=hb_ny
        )


def footprint_mask_and_prediction(
    *,
    batch: int,
    hb_x0: float,
    hb_y0: float,
    hb_nx: int,
    hb_ny: int,
    resolution: float,
    foot_xy_body: torch.Tensor,
    foot_height_body: torch.Tensor,
    foot_contact_mask: torch.Tensor | None,
    radius: float,
    device: torch.device,
    height_offset: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the footprint mask and kinematic ``height_scanner`` prediction under feet.

    Args:
        foot_height_body: Sole Z coordinate in the pelvis frame (meters, typically
            around ``-0.76 m`` on flat ground, i.e., ``sole_z - pelvis_z``).

    Returns:
        ``(footprint, prediction)`` where ``prediction`` is converted into the
        exact ``height_scanner`` convention ``clamp(pelvis_z - sole_z - 0.5, -1, 1)``.
    """
    x = hb_x0 + resolution * torch.arange(hb_nx, device=device, dtype=torch.float32)
    y = hb_y0 + resolution * torch.arange(hb_ny, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    grid_xy = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2)
    feet = foot_xy_body.to(device=device, dtype=torch.float32).reshape(batch, -1, 2)
    heights = foot_height_body.to(device=device, dtype=torch.float32).reshape(batch, -1)
    if foot_contact_mask is not None:
        contact = foot_contact_mask.to(device).bool().reshape_as(heights)
        count = contact.sum(dim=1, keepdim=True)
        mean = (heights * contact).sum(dim=1, keepdim=True) / count.clamp_min(1)
        heights = torch.where(contact | (count == 0), heights, mean)
    distance = torch.linalg.vector_norm(grid_xy.unsqueeze(1) - feet.unsqueeze(2), dim=-1)
    nearest = distance.argmin(dim=1)
    footprint = distance.amin(dim=1) <= float(radius)
    # sole_z - pelvis_z -> pelvis_z - sole_z - 0.5 (exact height_scanner convention).
    sole_height_scan = (-heights - float(height_offset)).clamp(-1.0, 1.0)
    prediction = sole_height_scan.gather(1, nearest)
    return footprint, prediction
