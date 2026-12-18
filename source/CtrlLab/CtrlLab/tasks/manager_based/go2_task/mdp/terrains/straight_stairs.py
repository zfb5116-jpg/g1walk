"""One straight flight: flat start, stairs up, a landing, stairs down.

The flight runs along +x, which is this robot's default heading. The tread is
the same height across the whole width, so there is no pyramid corner to yaw into.
"""

from __future__ import annotations

import numpy as np
import trimesh
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

HF_RES = 0.05
# Thickness under the lowest tread. Tops of the landings sit at z=0, just above the grid plane.
_Z_BOTTOM = -0.02
# Outside the walkway. The height-map sampler treats this as a hole.
_HOLE_Z = -5.0


def _spans(cfg, step_h: float | None = None) -> list[tuple[float, float, float]]:
    """Half-open x intervals ``[x0, x1)`` and the tread height."""
    sx = float(cfg.size[0])
    if step_h is None:
        step_h = float(cfg.step_height)
    step_w = float(cfg.step_width)
    n = int(cfg.num_steps)
    start = float(cfg.start_length)
    platform = float(cfg.platform_length)
    flight = n * step_w
    up_only = bool(getattr(cfg, "up_only", False))
    down_only = bool(getattr(cfg, "down_only", False))
    if up_only and down_only:
        raise ValueError("Straight stairs cannot be both up_only and down_only.")
    if down_only:
        used = start + flight
    elif up_only:
        used = start + platform + flight
    else:
        used = start + platform + 2.0 * flight
    if used >= sx - 0.5:
        raise ValueError(
            f"Straight stairs need a longer tile: used {used:.2f} m, size x is {sx:.2f} m."
        )
    top = n * step_h
    if down_only:
        spans = [(0.0, start, top)]
        x = start
        for i in range(n):
            spans.append((x, x + step_w, (n - 1 - i) * step_h))
            x += step_w
        spans.append((x, sx, 0.0))
        return spans
    spans: list[tuple[float, float, float]] = [(0.0, start, 0.0)]
    x = start
    for i in range(n):
        spans.append((x, x + step_w, (i + 1) * step_h))
        x += step_w
    if up_only:
        spans.append((x, sx, top))
        return spans
    spans.append((x, x + platform, top))
    x += platform
    for i in range(n):
        spans.append((x, x + step_w, (n - 1 - i) * step_h))
        x += step_w
    spans.append((x, sx, 0.0))
    return spans


def _walk_y(cfg) -> tuple[float, float]:
    """Y span of the tread. ``walk_width <= 0`` uses the full tile."""
    sy = float(cfg.size[1])
    width = float(getattr(cfg, "walk_width", 0.0) or 0.0)
    if width <= 0.0 or width >= sy:
        return 0.0, sy
    y0 = 0.5 * (sy - width)
    return y0, y0 + width


# Match the plum-pile meshes: one black surface, no alternating tread colors.
_COLOR_STAIR = np.array([0, 0, 0, 255], dtype=np.uint8)


def _span_color(index: int, z_top: float) -> np.ndarray:
    del index, z_top
    return _COLOR_STAIR


def _box(x0: float, x1: float, y0: float, y1: float, z_top: float, color: np.ndarray) -> trimesh.Trimesh:
    height = z_top - _Z_BOTTOM
    center = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z_top + _Z_BOTTOM) * 0.5)
    mesh = trimesh.creation.box(
        (x1 - x0, y1 - y0, height),
        trimesh.transformations.translation_matrix(center),
    )
    mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
    return mesh


def _heightfield(
    spans: list[tuple[float, float, float]],
    sx: float,
    sy: float,
    y0: float,
    y1: float,
) -> np.ndarray:
    """Corner-origin meters. Cells off the walkway are holes."""
    nx = max(1, int(round(sx / HF_RES)))
    ny = max(1, int(round(sy / HF_RES)))
    hf = np.full((nx, ny), _HOLE_Z, dtype=np.float32)
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * HF_RES
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * HF_RES
    iy = np.flatnonzero((ys >= y0) & (ys < y1 if y1 < sy - 1.0e-6 else ys <= sy + 1.0e-6))
    for i, (x0, x1, z_top) in enumerate(spans):
        if i == len(spans) - 1:
            mask = (xs >= x0) & (xs <= sx + 1.0e-6)
        else:
            mask = (xs >= x0) & (xs < x1)
        hf[np.ix_(np.flatnonzero(mask), iy)] = z_top
    return hf


def _curriculum_step_height(difficulty: float, cfg) -> float:
    """Riser height for this row.

    A fixed ``step_height`` keeps the play demo unchanged. When
    ``step_height_range`` is set, row 0 is a flat tile. Later rows spread the
    range, so the first stair row is the shallow end and the last row is the
    deep end.
    """
    height_range = getattr(cfg, "step_height_range", None)
    if height_range is None:
        return float(cfg.step_height)
    n_rows = max(2, int(getattr(cfg, "curriculum_num_rows", 6)))
    d = float(np.clip(difficulty, 0.0, 1.0))
    row = min(n_rows - 1, int(d * n_rows))
    if row <= 0:
        return 0.0
    t = float(row - 1) / float(max(1, n_rows - 2))
    h0, h1 = float(height_range[0]), float(height_range[1])
    return h0 + t * (h1 - h0)


def _flat_tile(cfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Full-tile plane. Row 0 uses this so the first curriculum level has no risers or side pits."""
    sx, sy = float(cfg.size[0]), float(cfg.size[1])
    mesh = _box(0.0, sx, 0.0, sy, 0.0, _COLOR_STAIR)
    hf = _heightfield([(0.0, sx, 0.0)], sx, sy, 0.0, sy)
    mesh.metadata["heightfield_m"] = hf
    mesh.metadata["hf_resolution"] = HF_RES
    margin = float(getattr(cfg, "spawn_edge_margin", 0.0) or 0.0)
    origin_y = min(max(margin, 0.2), sy - 0.2) if margin > 0.0 else 0.5 * sy
    origin = np.array([0.5 * float(cfg.start_length), origin_y, 0.0])
    return [mesh], origin


def straight_flight_terrain(difficulty: float, cfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Up stairs, a landing, then down stairs. Spawn is the middle of the start landing."""
    step_h = _curriculum_step_height(difficulty, cfg)
    if step_h <= 1.0e-6:
        return _flat_tile(cfg)
    sx, sy = float(cfg.size[0]), float(cfg.size[1])
    spans = _spans(cfg, step_h)
    y0, y1 = _walk_y(cfg)
    meshes = [
        _box(x0, x1, y0, y1, z_top, _span_color(i, z_top)) for i, (x0, x1, z_top) in enumerate(spans)
    ]
    hf = _heightfield(spans, sx, sy, y0, y1)
    meshes[0].metadata["heightfield_m"] = hf
    meshes[0].metadata["hf_resolution"] = HF_RES
    # Default spawn is the tread center. A positive margin puts the spawn that
    # far from the -y edge, so a side camera sees the risers next to the feet
    # while the rest of the width stays on the far side.
    margin = float(getattr(cfg, "spawn_edge_margin", 0.0) or 0.0)
    origin_y = min(max(margin, 0.2), sy - 0.2) if margin > 0.0 else 0.5 * sy
    # Down-only spawn stands on the high landing, so the origin height is the top tread.
    origin_z = float(cfg.num_steps) * step_h if getattr(cfg, "down_only", False) else 0.0
    origin = np.array([0.5 * float(cfg.start_length), origin_y, origin_z])
    return meshes, origin


@configclass
class StraightFlightTerrainCfg(SubTerrainBaseCfg):
    """Straight up-then-down stairs. ``size`` comes from the terrain generator."""

    function = straight_flight_terrain

    step_height: float = 0.08
    """Riser height (m)."""
    step_width: float = 0.30
    """Tread depth along +x (m)."""
    num_steps: int = 6
    """Steps up, and the same number back down."""
    start_length: float = 2.0
    """Flat landing before the first riser (m). The robot spawns at its midpoint."""
    platform_length: float = 2.0
    """Flat landing at the top (m)."""
    walk_width: float = 0.0
    """Tread width along y (m). 0 uses the full tile. Sides outside this are holes."""
    spawn_edge_margin: float = 0.0
    """Meters from the -y edge to the spawn. 0 keeps the spawn at the tread center."""
    up_only: bool = False
    """Keep the landing at the top. No descending flight."""
    down_only: bool = False
    """Start on the high landing and descend. No climbing flight."""
    step_height_range: tuple[float, float] | None = None
    """Curriculum riser range. When set, ``step_height`` is ignored for training."""
    curriculum_num_rows: int = 6
    """Rows the range is spread across. Must match the terrain generator."""
