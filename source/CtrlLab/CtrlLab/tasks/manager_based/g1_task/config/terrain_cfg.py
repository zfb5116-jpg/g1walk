import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

from ...go2_task.mdp.terrains.rat_guard_terrain import rat_guard_terrain
from ...go2_task.mdp.terrains.straight_stairs import StraightFlightTerrainCfg, straight_flight_terrain
from ...go2_task.mdp.terrains.straight_up_stairs import straight_up_stairs_terrain

ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=12,  # curriculum level
    num_cols=13,  # terrain type number
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            # proportion=0.2,
            step_height_range=(0.02, 0.12),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            # proportion=0.2,
            step_height_range=(0.02, 0.12),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_low": terrain_gen.MeshPyramidStairsTerrainCfg(
            step_height_range=(0.04, 0.08),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_high": terrain_gen.MeshPyramidStairsTerrainCfg(
            step_height_range=(0.16, 0.24),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv_high": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            step_height_range=(0.16, 0.24),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            obstacle_height_mode="choice",
            obstacle_width_range=(0.20, 0.50),
            obstacle_height_range=(0.02, 0.12),
            num_obstacles=30,
            platform_width=2.0,
        ),
        "wave": terrain_gen.HfWaveTerrainCfg(
            amplitude_range=(0.02, 0.08),
            num_waves=4,
            border_width=0.1,
        ),
        "stepping_stones": terrain_gen.HfSteppingStonesTerrainCfg(
            stone_height_max=0.08,
            stone_width_range=(0.30, 0.60),
            stone_distance_range=(0.05, 0.20),
            holes_depth=-0.20,
            platform_width=2.0,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            # proportion=0.2,
            grid_width=0.45,
            grid_height_range=(0.025, 0.1),
            platform_width=2.0
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            # proportion=0.2,
            noise_range=(0.01, 0.06),
            noise_step=0.01,
            border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            # proportion=0.2,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            # proportion=0.2,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25
        ),
        "flat": terrain_gen.HfPyramidSlopedTerrainCfg(
            # proportion=0.2,
            slope_range=(0.0, 0.0),
            platform_width=2.0,
            border_width=0.25
        ),
    },
)
"""Rough terrains configuration."""


@configclass
class G1RatGuardTerrainCfg(SubTerrainBaseCfg):
    """Go2 rodent-guard slab. Row 0 is flat; later rows are thin plates."""

    function = rat_guard_terrain
    curriculum_num_rows: int = 10
    thickness: float = 0.05
    # Row 1 is 12 cm. The last row stays at 28 cm, above the 20 cm stair max.
    height_range: tuple[float, float] = (0.12, 0.28)
    plate_x: tuple[float, ...] = (2.425, 4.025, 5.625)
    spawn_x: float = 1.625
    # Negative margin: the plate overhangs the 8 m slab by 1 m on each side.
    # A flush plate still lets a swing foot hook around the end.
    lateral_margin: float = -1.0
    forward_gap: float = 2.0


G1_RAT_GUARD_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(10.0, 8.0),
    border_width=0.0,
    num_rows=10,
    num_cols=1,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "rat_guard": G1RatGuardTerrainCfg(proportion=1.0),
    },
)
"""8 m slab, three 5 cm plates, then a pit. Plate height runs from 12 cm to 28 cm."""


@configclass
class G1RatGuardStepOverTerrainCfg(SubTerrainBaseCfg):
    """G1 rodent-guard step-over curriculum: 2 cm -> 20 cm in 10 rows (2 cm/level).

    Four 5 cm-thick plates span the full 8 m tile width at 1.6 m spacing along +x
    on a continuous 10 m flat slab (no end pit). Each plate is centered on the
    5 cm heightfield/LiDAR grid so both ``height_scanner`` and MID-360S 3D world
    elevation mapping capture the exact plate height cleanly.
    """

    function = rat_guard_terrain
    curriculum_num_rows: int = 10
    flat_first_row: bool = False
    thickness: float = 0.05
    # Row 0 = 2 cm, Row 1 = 4 cm, ..., Row 9 = 20 cm.
    height_range: tuple[float, float] = (0.02, 0.20)
    # Four plates spaced 1.60 m apart (~4-5 G1 strides), 1.425 m ahead of spawn
    # so the head-mounted MID-360S scans Plate 1 cleanly before stepping over it.
    plate_x: tuple[float, ...] = (2.825, 4.425, 6.025, 7.625)
    spawn_x: float = 1.40
    lateral_margin: float = -0.5
    forward_gap: float = 0.0


G1_RAT_GUARD_STEP_OVER_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(10.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=8,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "rat_guard_step_over": G1RatGuardStepOverTerrainCfg(proportion=1.0),
    },
)
"""10-level rodent-guard curriculum (2 cm to 20 cm, 4 plates per 10x8 m tile, no pit)."""


@configclass
class G1StraightUpStairsTerrainCfg(SubTerrainBaseCfg):
    """Row 0 is flat. Later rows are a flat start plus a straight flight up."""

    function = straight_up_stairs_terrain
    curriculum_num_rows: int = 10
    # Row 1 is 4 cm. The last row is 20 cm, the old stair maximum.
    height_range: tuple[float, float] = (0.04, 0.20)
    step_width: float = 0.35
    num_steps: int = 10
    # Flat ground before the first riser. The spawn sits in the middle of it.
    start_length: float = 1.6
    spawn_x: float = 0.8
    # Empty strip in front of the 8 m slab, same as the rodent-guard tiles.
    forward_gap: float = 2.0


# 8 m of flat-then-stairs plus the forward pit. Same footprint as the rodent guard.
G1_STRAIGHT_UP_TILE_SIZE = (10.0, 8.0)
# The top landing starts at x = 1.6 + 10*0.35 = 5.1 m, which is 4.3 m from the
# spawn. 0.8 m further puts the pelvis on that landing and the trailing foot
# past the last riser. The pit is still about 2.1 m farther on.
G1_STRAIGHT_UP_PLATFORM_DISTANCE = 1.6 + 10 * 0.35 - 0.8 + 0.8
# Standing pelvis is about 0.9 m above the tread. 0.55 m still rejects a fall
# and a robot that is more than one step below the top.
G1_STRAIGHT_UP_MIN_PELVIS_ABOVE_TOP = 0.55


G1_STRAIGHT_UP_STAIRS_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=2025,
    size=G1_STRAIGHT_UP_TILE_SIZE,
    border_width=0.0,
    num_rows=10,
    num_cols=1,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "straight_up_stairs": G1StraightUpStairsTerrainCfg(proportion=1.0),
    },
)
"""Ten tiles. Row 0 is flat. Rows 1–9 climb straight ahead, then a pit."""

@configclass
class G1StraightFlightTerrainCfg(StraightFlightTerrainCfg):
    """A straight descent off a 2.4 m wide landing with holes on both sides.

    The pyramid tiles let a robot drift sideways onto a neighbouring tread or
    tumble out and still cover ground. This one is the tested 2.4 m flight, so
    the first step off the landing and the last step down to the floor are in
    the training distribution.
    """

    # 1.2 m landing + 4 treads of 0.35 m uses 2.6 m of the 6 m tile.
    num_steps: int = 4
    step_width: float = 0.35
    step_height: float = 0.10
    # Row 0 is flat. Rows 1–5 run from 4 cm to 20 cm.
    step_height_range: tuple[float, float] = (0.04, 0.20)
    curriculum_num_rows: int = 6
    start_length: float = 1.2
    platform_length: float = 1.2
    walk_width: float = 2.4
    spawn_edge_margin: float = 0.0
    # Spawn on the high landing, so walking +x is a descent. The origin height
    # is then the top tread and the descent can be measured from it.
    down_only: bool = True


# Row 0 is flat on every column. From row 1, one column climbs, one descends,
# and one stays flat, so passing the flat level trains both together. The
# descent spawns on the high landing. Risers run from 4 cm to 20 cm. The
# stair walkway is 2.4 m.
STAIR_STRAIGHT_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(6.0, 6.0),
    border_width=20.0,
    num_rows=6,
    num_cols=3,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "straight_up": G1StraightFlightTerrainCfg(
            proportion=1.0, up_only=True, down_only=False
        ),
        "straight_down": G1StraightFlightTerrainCfg(
            proportion=1.0, up_only=False, down_only=True
        ),
        "flat": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=1.0,
            slope_range=(0.0, 0.0),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)


STAIR_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(6.0, 6.0),
    border_width=20.0,
    num_rows=6,  # more gradual G1 stair curriculum
    num_cols=8,  # terrain type number
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "stairs_low": terrain_gen.MeshPyramidStairsTerrainCfg(
            # Begin around the reconstructed package's shallow L0 stair scale.
            step_height_range=(0.02, 0.05),
            step_width=0.35,
            platform_width=3.0,
            border_width=0.3,
            holes=False,
        ),
        "stairs_mid": terrain_gen.MeshPyramidStairsTerrainCfg(
            step_height_range=(0.04, 0.08),
            step_width=0.35,
            platform_width=3.0,
            border_width=0.3,
            holes=False,
        ),
        "stairs_high": terrain_gen.MeshPyramidStairsTerrainCfg(
            # The last curriculum band reaches the requested 20 cm step.
            # Rows still progress from the shallow end of this range, so the
            # policy is not exposed to the full height at the start of training.
            step_height_range=(0.08, 0.20),
            step_width=0.35,
            platform_width=3.0,
            border_width=0.3,
            holes=False,
        ),
        "stairs_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            step_height_range=(0.02, 0.08),
            step_width=0.35,
            platform_width=3.0,
            border_width=0.3,
            holes=False,
        ),
        "stairs_down_high": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            step_height_range=(0.08, 0.20),
            step_width=0.35,
            platform_width=3.0,
            border_width=0.3,
            holes=False,
        ),
        "rough_steps": terrain_gen.HfRandomUniformTerrainCfg(
            noise_range=(0.01, 0.04),
            noise_step=0.01,
            border_width=0.1,
        ),
        "flat": terrain_gen.HfPyramidSlopedTerrainCfg(
            slope_range=(0.0, 0.0),
            platform_width=2.0,
            border_width=0.25,
        ),
        "straight_flight": G1StraightFlightTerrainCfg(proportion=1.0),
    }
)
SLOPE_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,  # curriculum level
    num_cols=7,  # terrain type number
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            # proportion=0.2,
            slope_range=(0.4, 0.4),
            platform_width=2.0,
            border_width=0.1
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            # proportion=0.2,
            slope_range=(0.4, 0.4),
            platform_width=2.0,
            border_width=0.1
        ),
    }
)

BOXES_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(80.0, 80.0),
    border_width=1.0,
    num_rows=1,  # curriculum level
    num_cols=1,  # terrain type number
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            # proportion=0.2,
            grid_width=0.45,
            grid_height_range=(0.06, 0.06),
            platform_width=1.0
        ),
    }
)

RANDOM_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(80.0, 80.0),
    border_width=1.0,
    num_rows=1,  # curriculum level
    num_cols=1,  # terrain type number
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            # proportion=0.2,
            noise_range=(0.01, 0.06),
            noise_step=0.01,
            border_width=0.1
        ),
    }
)

FLAT_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,  # curriculum level
    num_cols=7,  # terrain type number
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.HfPyramidSlopedTerrainCfg(
            # proportion=0.2,
            slope_range=(0.0, 0.0),
            platform_width=2.0,
            border_width=0.1
        ),
    }
)


G1_BISHE_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,  # 10 difficulty levels (stairs focused on 8-16 cm with varied tread widths for robustness)
    num_cols=20,  # 7 up-stair (35%: 29/30/32cm treads) + 5 down-stair (25%: 29/30cm) + 8 other terrains (40%)
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=3.0 / 20.0,
            step_height_range=(0.08, 0.16),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_varied": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=2.0 / 20.0,
            step_height_range=(0.08, 0.16),
            step_width=0.29,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=4.0 / 20.0,
            step_height_range=(0.08, 0.16),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv_narrow": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=2.0 / 20.0,
            step_height_range=(0.08, 0.16),
            step_width=0.29,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv_wide": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=1.0 / 20.0,
            step_height_range=(0.08, 0.16),
            step_width=0.32,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=2.0 / 20.0,
            grid_width=0.45,
            grid_height_range=(0.025, 0.10),
            platform_width=2.0,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=2.0 / 20.0,
            noise_range=(0.01, 0.06),
            noise_step=0.01,
            border_width=0.25,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=1.0 / 20.0,
            slope_range=(0.0, 0.40),
            platform_width=2.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=1.0 / 20.0,
            slope_range=(0.0, 0.40),
            platform_width=2.0,
            border_width=0.25,
        ),
        "flat": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=2.0 / 20.0,
            slope_range=(0.0, 0.0),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)
"""7-in-1 multi-terrain curriculum (stairs up/down 1-16cm, boxes 2.5-10cm, rough 1-6cm, slopes ±22°, flat)."""

