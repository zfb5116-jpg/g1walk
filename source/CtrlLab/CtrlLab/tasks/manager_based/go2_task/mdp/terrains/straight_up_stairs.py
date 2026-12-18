"""Straight ascending stairs, laid out like the rodent-guard tiles.

Each curriculum row is its own tile. The walkable ground is 8 m and faces +x.
Past that the cell is empty, so the height scan and the feet both see a pit
instead of the next tile. Row 0 is a flat slab. Later rows keep a flat first
level, then a straight flight. The tread is the same height across the width,
so there is no pyramid corner to yaw into.
"""

from __future__ import annotations

import numpy as np
import trimesh

# Solid thickness under the lowest tread. The flat start sits at z=0.
_Z_BOTTOM = -0.02


def _row_and_height(difficulty: float, cfg) -> tuple[int, float]:
    """Map Isaac's jittered difficulty back onto one curriculum row."""
    n_rows = max(2, int(getattr(cfg, "curriculum_num_rows", 10)))
    d = float(np.clip(difficulty, 0.0, 1.0))
    row = min(n_rows - 1, int(d * n_rows))
    if row == 0:
        return row, 0.0
    t = float(row - 1) / float(max(1, n_rows - 2))
    h0, h1 = float(cfg.height_range[0]), float(cfg.height_range[1])
    return row, h0 + t * (h1 - h0)


def _spans(cfg, step_h: float) -> list[tuple[float, float, float]]:
    """Half-open x intervals ``[x0, x1)`` and the tread height, ending at the pit."""
    sx, _sy = float(cfg.size[0]), float(cfg.size[1])
    gap = float(cfg.forward_gap)
    walkable = sx - gap
    start = float(cfg.start_length)
    step_w = float(cfg.step_width)
    n = int(cfg.num_steps)
    flight = n * step_w
    if start + flight >= walkable - 0.2:
        raise ValueError(
            f"Straight-up stairs need a longer slab: start+flight={start + flight:.2f} m, "
            f"walkable={walkable:.2f} m."
        )
    if step_h <= 0.0:
        return [(0.0, walkable, 0.0)]
    spans: list[tuple[float, float, float]] = [(0.0, start, 0.0)]
    x = start
    for i in range(n):
        spans.append((x, x + step_w, (i + 1) * step_h))
        x += step_w
    spans.append((x, walkable, n * step_h))
    return spans


def _box(x0: float, x1: float, y0: float, y1: float, z_top: float) -> trimesh.Trimesh:
    height = z_top - _Z_BOTTOM
    center = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z_top + _Z_BOTTOM) * 0.5)
    return trimesh.creation.box(
        (x1 - x0, y1 - y0, max(height, 0.01)),
        trimesh.transformations.translation_matrix(center),
    )


def straight_up_stairs_terrain(difficulty: float, cfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Flat first level, then stairs up. Spawn is on the flat, short of the first riser."""
    _row, step_h = _row_and_height(difficulty, cfg)
    sy = float(cfg.size[1])
    spans = _spans(cfg, step_h)
    meshes = [_box(x0, x1, 0.0, sy, z_top) for x0, x1, z_top in spans]
    spawn_x = float(cfg.spawn_x)
    walkable = spans[-1][1]
    spawn_x = float(np.clip(spawn_x, 0.2, min(float(cfg.start_length), walkable) - 0.2))
    origin = np.array([spawn_x, 0.5 * sy, 0.0])
    return meshes, origin
