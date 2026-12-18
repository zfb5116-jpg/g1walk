"""Rolling visible-height history used to fill the LiDAR blind zone under G1."""

from __future__ import annotations

import math

import torch


class UnderfootHistoryMap:
    """Per-environment world XY height history, queried in the current yaw frame."""

    def __init__(
        self,
        *,
        resolution: float = 0.05,
        size: float = 4.0,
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
        self.height_w[ids] = float("-inf")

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
        root_cell = torch.floor(root_xy / self.resolution).long()
        new_origin = root_cell - self.cells // 2
        if self.origin_cell is None:
            self.origin_cell = new_origin
            return
        delta = new_origin - self.origin_cell
        if not bool(torch.any(delta)):
            return

        rows = torch.arange(self.cells, device=self.device).view(1, -1, 1)
        cols = torch.arange(self.cells, device=self.device).view(1, 1, -1)
        source_y = rows - delta[:, 1].view(-1, 1, 1)
        source_x = cols - delta[:, 0].view(-1, 1, 1)
        inside = (
            (source_y >= 0)
            & (source_y < self.cells)
            & (source_x >= 0)
            & (source_x < self.cells)
        )
        source_flat = (source_y.clamp(0, self.cells - 1) * self.cells + source_x.clamp(0, self.cells - 1)).view(
            self.height_w.shape[0], -1
        )
        shifted = torch.gather(self.height_w.view(self.height_w.shape[0], -1), 1, source_flat).view_as(self.height_w)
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
        x = hb_x0 + self.resolution * torch.arange(hb_nx, device=self.device)
        y = hb_y0 + self.resolution * torch.arange(hb_ny, device=self.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        body_xy = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2).expand(batch, -1, -1)
        world_xy = self._yaw_rotate(body_xy, root_quat) + root_pos[:, :2].unsqueeze(1)
        return world_xy

    def update(
        self,
        height_body: torch.Tensor,
        hit_mask: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        *,
        hb_x0: float,
        hb_y0: float,
        hb_nx: int,
        hb_ny: int,
    ) -> None:
        """Insert current visible cells before querying historical support."""
        self._ensure(root_pos.shape[0])
        self._shift(root_pos[:, :2])
        assert self.height_w is not None and self.origin_cell is not None
        world_xy = self._current_grid_world_xy(
            root_pos, root_quat, hb_x0=hb_x0, hb_y0=hb_y0, hb_nx=hb_nx, hb_ny=hb_ny
        )
        cell = torch.floor(world_xy / self.resolution).long() - self.origin_cell.unsqueeze(1)
        valid = (hit_mask > 0.5) & (cell[..., 0] >= 0) & (cell[..., 0] < self.cells)
        valid &= (cell[..., 1] >= 0) & (cell[..., 1] < self.cells)
        flat_cell = cell[..., 1] * self.cells + cell[..., 0]
        world_height = height_body.reshape(height_body.shape[0], -1) + root_pos[:, 2:3]
        self.height_w.view(self.height_w.shape[0], -1).scatter_reduce_(
            1,
            flat_cell.clamp(0, self.cells * self.cells - 1),
            torch.where(valid, world_height, torch.full_like(world_height, float("-inf"))),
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
        self._ensure(root_pos.shape[0])
        self._shift(root_pos[:, :2])
        assert self.height_w is not None and self.origin_cell is not None
        world_xy = self._current_grid_world_xy(
            root_pos, root_quat, hb_x0=hb_x0, hb_y0=hb_y0, hb_nx=hb_nx, hb_ny=hb_ny
        )
        cell = torch.floor(world_xy / self.resolution).long() - self.origin_cell.unsqueeze(1)
        valid = (cell[..., 0] >= 0) & (cell[..., 0] < self.cells)
        valid &= (cell[..., 1] >= 0) & (cell[..., 1] < self.cells)
        flat_cell = cell[..., 1] * self.cells + cell[..., 0]
        world_height = torch.gather(
            self.height_w.view(self.height_w.shape[0], -1),
            1,
            flat_cell.clamp(0, self.cells * self.cells - 1),
        )
        valid &= torch.isfinite(world_height)
        body_height = world_height - root_pos[:, 2:3]
        return body_height, valid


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the footprint mask and kinematic height used when history is empty."""
    x = hb_x0 + resolution * torch.arange(hb_nx, device=device)
    y = hb_y0 + resolution * torch.arange(hb_ny, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    grid_xy = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2)
    feet = foot_xy_body.to(device).reshape(batch, -1, 2)
    heights = foot_height_body.to(device).reshape(batch, -1)
    if foot_contact_mask is not None:
        contact = foot_contact_mask.to(device).bool().reshape_as(heights)
        count = contact.sum(dim=1, keepdim=True)
        mean = (heights * contact).sum(dim=1, keepdim=True) / count.clamp_min(1)
        heights = torch.where(contact | (count == 0), heights, mean)
    distance = torch.linalg.vector_norm(grid_xy.unsqueeze(1) - feet.unsqueeze(2), dim=-1)
    nearest = distance.argmin(dim=1)
    footprint = distance.amin(dim=1) <= float(radius)
    prediction = heights.gather(1, nearest)
    return footprint, prediction
