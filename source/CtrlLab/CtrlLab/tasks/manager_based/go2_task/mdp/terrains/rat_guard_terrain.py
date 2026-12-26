"""Rodent-guard plates on a walkable slab, with a real pit where the height map is void.

Every curriculum row is its own tile. The walkable ground is 8 m. Past that, in
the forward direction, the cell is empty: the height map reads a hole and the
mesh has no ground, so the robot cannot walk onto the next tile unseen.
Row 0 is flat. Later rows add 2 cm plates centered on the 5 cm height grid.
"""

from __future__ import annotations

import numpy as np
import trimesh

# Height-map void. Matches the sampler's out-of-range fill and stays below
# ``void_hit_z_max`` (-2), so these cells are reported as holes.
HOLE_Z = -5.0
HF_RES = 0.05


def _ground_plane(size: tuple[float, float]) -> trimesh.Trimesh:
    """Walkable plane from (0, 0, 0) to (size_x, size_y, 0). Not the whole cell."""
    sx, sy = float(size[0]), float(size[1])
    vertices = np.array(
        [[sx, sy, 0.0], [sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[1, 0, 2], [2, 3, 1]])
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def _cell_span(sx: float, sy: float, gap: float) -> tuple[int, int, int]:
    nx = max(1, int(round(sx / HF_RES)))
    ny = max(1, int(round(sy / HF_RES)))
    ground_x = max(HF_RES, float(sx) - float(gap))
    # Cells whose centers lie on the slab. 8 m / 5 cm = 160, so the pit starts at x=8.
    ix_ground = int(np.clip(round(ground_x / HF_RES), 1, nx))
    return nx, ny, ix_ground


def _paint_heightfield(
    sx: float,
    sy: float,
    gap: float,
    plates: list[tuple[float, float, float, float, float]],
) -> np.ndarray:
    """Centered-index heightfield: ground, then plates, then a forward pit."""
    nx, ny, ix_ground = _cell_span(sx, sy, gap)
    hf = np.full((nx, ny), HOLE_Z, dtype=np.float32)
    hf[:ix_ground, :] = 0.0
    xs = (np.arange(nx) + 0.5) * HF_RES
    ys = (np.arange(ny) + 0.5) * HF_RES
    for cx, cy, length_x, length_y, height in plates:
        ix = np.flatnonzero(np.abs(xs - cx) <= 0.5 * length_x)
        iy = np.flatnonzero(np.abs(ys - cy) <= 0.5 * length_y)
        if ix.size == 0 or iy.size == 0:
            continue
        block = hf[np.ix_(ix, iy)]
        hf[np.ix_(ix, iy)] = np.maximum(block, height)
    return hf


def _attach_heightfield(mesh: trimesh.Trimesh, hf: np.ndarray) -> None:
    mesh.metadata["heightfield_m"] = hf
    mesh.metadata["hf_resolution"] = HF_RES


def _spawn_origin(cfg, ground_x: float, sy: float) -> np.ndarray:
    """One standing point behind the plates, on the slab. Same x on every row."""
    spawn_x = float(getattr(cfg, "spawn_x", 0.5 * ground_x))
    spawn_x = float(np.clip(spawn_x, 0.2, ground_x - 0.2))
    return np.array([spawn_x, 0.5 * sy, 0.0])


def rat_guard_flat_terrain(difficulty: float, cfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Walkable slab and a forward pit. One spawn, no plates."""
    del difficulty
    sx, sy = float(cfg.size[0]), float(cfg.size[1])
    gap = float(getattr(cfg, "forward_gap", 0.0))
    _, _, ix_ground = _cell_span(sx, sy, gap)
    ground_x = ix_ground * HF_RES
    mesh = _ground_plane((ground_x, sy))
    _attach_heightfield(mesh, _paint_heightfield(sx, sy, gap, []))
    return [mesh], _spawn_origin(cfg, ground_x, sy)


def rat_guard_terrain(difficulty: float, cfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a slab with rodent-guard plates across curriculum difficulty rows.

    When ``cfg.flat_first_row`` is True (legacy default), row 0 is flat and rows
    ``1..n_rows-1`` ramp linearly across ``cfg.height_range``. When False, rows
    ``0..n_rows-1`` ramp linearly from ``height_range[0]`` to ``height_range[1]``
    (e.g., 2 cm -> 20 cm in 2 cm steps over 10 rows).
    """
    n_rows = max(2, int(getattr(cfg, "curriculum_num_rows", 10)))
    flat_first = bool(getattr(cfg, "flat_first_row", True))
    d = float(np.clip(difficulty, 0.0, 1.0))
    row = min(n_rows - 1, int(d * n_rows))
    if flat_first and row == 0:
        return rat_guard_flat_terrain(0.0, cfg)

    if flat_first:
        t = float(row - 1) / float(max(1, n_rows - 2))
    else:
        t = float(row) / float(max(1, n_rows - 1))
    height = float(cfg.height_range[0]) + t * (float(cfg.height_range[1]) - float(cfg.height_range[0]))
    sx, sy = float(cfg.size[0]), float(cfg.size[1])
    gap = float(getattr(cfg, "forward_gap", 0.0))
    _, _, ix_ground = _cell_span(sx, sy, gap)
    ground_x = ix_ground * HF_RES
    origin = _spawn_origin(cfg, ground_x, sy)
    length_y = max(0.2, sy - 2.0 * float(cfg.lateral_margin))
    thickness = float(cfg.thickness)
    plates: list[tuple[float, float, float, float, float]] = []
    meshes: list[trimesh.Trimesh] = [_ground_plane((ground_x, sy))]
    # ``plate_x`` is on the slab, not an offset from the spawn.
    for plate_x in cfg.plate_x:
        center = (float(plate_x), float(origin[1]), 0.5 * height)
        if center[0] + 0.5 * thickness > ground_x:
            continue
        plates.append((center[0], center[1], thickness, length_y, height))
        meshes.append(
            trimesh.creation.box(
                (thickness, length_y, height),
                trimesh.transformations.translation_matrix(center),
            )
        )
    _attach_heightfield(meshes[0], _paint_heightfield(sx, sy, gap, plates))
    return meshes, origin
