import math
import os

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.managers import (
    CurriculumTermCfg as CurrTerm,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
)
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from .assets import (
    G1_FOOT_BODY_NAMES,
    G1_HEIGHT_SCANNER_PRIM_PATH,
    G1_LIDAR_RECON_CHECKPOINT,
    G1_MID360S_CHECKPOINT,
    G1_MID360_PRIM_PATH,
    G1_SPAWN_HEIGHT,
    G1_WAIST_JOINT_NAMES,
    UNITREE_G1_CFG,
)
from .config import *
from . import mdp as g1_mdp
from .lidar_hb_pattern import YuHbLidarPatternCfg
from .mdp.lidar_observations import reconstructed_mid360_height_scan
from .perception import get_reconstructor_profile


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a Unitree G1 humanoid."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        max_init_terrain_level=2,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )

    robot: ArticulationCfg = UNITREE_G1_CFG.copy()

    height_scanner = RayCasterCfg(
        prim_path=G1_HEIGHT_SCANNER_PRIM_PATH,
        # Center the map 0.3 m ahead of the pelvis: x in [-0.5, 1.1] m.
        offset=RayCasterCfg.OffsetCfg(pos=(0.3, 0.0, 20.0)),
        ray_alignment="yaw",
        # TerProg H^b: 33 x 17 samples, 5 cm resolution, 1.6 x 0.8 m window.
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[1.6, 0.8]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    lidar: RayCasterCfg | None = None
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class RobotRoughEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for G1 locomotion velocity tracking."""

    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=3.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    feet_body_names = G1_FOOT_BODY_NAMES

    def __post_init__(self):
        """Post initialization."""
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2 ** 15

        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.lidar is not None:
            self.scene.lidar.update_period = self.decimation * self.sim.dt

        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False

        self.commands.base_velocity.resampling_time_range = (8, 12)



@configclass
class RobotRoughPlayEnvCfg(RobotRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.scene.terrain.max_init_terrain_level = 5
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.2)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.25, 0.25)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)


def _apply_g1_flat_reward_v1(cfg) -> None:
    """Apply the flat-only fixed-heading reward set plus the six gait terms."""
    rewards = cfg.rewards

    # Motion and anti-yaw objectives, all expressed around target heading 0.
    rewards.tracking_lin_vel_x.weight = 8.0
    rewards.tracking_lin_vel_x.params.update(
        {
            "std": 0.25,
            "command_relative": False,
            "world_frame": False,
            "command_threshold": 0.05,
        }
    )
    rewards.forward_progress = RewTerm(
        func=g1_mdp.forward_progress,
        weight=4.0,
        params={"command_name": "base_velocity", "command_threshold": 0.05},
    )
    rewards.heading_tracking = RewTerm(
        func=g1_mdp.heading_tracking,
        weight=4.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "use_target_heading": True,
        },
    )
    rewards.flat_yaw = RewTerm(
        func=g1_mdp.flat_yaw_l1,
        weight=-5.0,
        params={
            "command_name": "base_velocity",
            "deadband": 0.05,
            "max_value": math.pi,
        },
    )
    rewards.yaw_rate_penalty = RewTerm(
        func=g1_mdp.yaw_rate_penalty,
        weight=-0.5,
        params={"command_name": "base_velocity"},
    )
    rewards.lateral_offset = RewTerm(
        func=g1_mdp.lateral_offset_l2,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "target_frame": True,
            "deadband": 0.0,
            "max_value": None,
        },
    )
    rewards.facing_travel = RewTerm(
        func=g1_mdp.facing_travel_direction,
        weight=-6.0,
        params={"min_speed": 0.15, "start_angle": 1.5708, "limit_angle": 3.1416},
    )
    rewards.lin_vel_y.weight = -0.8
    rewards.lin_vel_y.params.update(
        {"world_frame": False, "linear": False, "deadband": 0.0, "max_value": None}
    )

    # Body stability.
    rewards.base_linear_velocity.weight = -1.0
    rewards.base_angular_velocity.weight = -0.25
    rewards.base_lateral_acc = None
    rewards.base_acc = None
    rewards.base_height.weight = -10.0
    rewards.base_height.params["use_forward_drop"] = False
    rewards.flat_orientation.weight = -2.5
    rewards.com_sway = RewTerm(
        func=g1_mdp.com_sway_l2,
        weight=-1.0,
        params={
            "lateral_weight": 1.0,
            "foreaft_weight": 1.0,
            "vertical_weight": 1.0,
            "ema_alpha": 0.1,
            "max_value": 0.25,
        },
    )

    # Joint dynamics and action smoothness.
    rewards.joint_vel.weight = -8.0e-4
    rewards.joint_acc.weight = -2.0e-7
    rewards.joint_torques.weight = -2.0e-5
    rewards.joint_power.weight = -1.5e-4
    rewards.joint_power_var = None
    rewards.action_rate.weight = -0.01
    rewards.action_rate2.weight = -0.005

    # Joint posture.
    rewards.joint_leg_deviation.weight = -0.3
    rewards.joint_leg_deviation.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"]
    )
    rewards.joint_hip_pitch_deviation = RewTerm(
        func=g1_mdp.joint_deviation_l2,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_pitch_joint"])},
    )
    rewards.joint_waist_deviation.weight = -1.5
    rewards.joint_waist_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_WAIST_JOINT_NAMES)},
    )
    rewards.joint_arm_deviation.weight = -0.1

    # G1 joint limits.
    rewards.dof_pos_limits.weight = -10.0
    rewards.dof_vel_limits.weight = -10.0
    rewards.dof_tor_limits.weight = -10.0

    # Biped gait set from the attachment; pure flat swing-time window replaces
    # feet_stair_clearance and has no terrain-height dependency.
    rewards.feet_no_fly.weight = 0.5
    rewards.feet_no_fly.params["max_air_time"] = 0.55
    rewards.feet_alternating = RewTerm(
        func=g1_mdp.feet_alternating,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
            ),
            "command_threshold": 0.10,
        },
    )
    rewards.feet_single_stance.weight = 2.0
    rewards.feet_single_stance.params["target_time"] = 0.35
    rewards.feet_contact_time.weight = 0.2
    rewards.feet_contact_time.params["threshold"] = 0.45
    rewards.feet_swing_time = RewTerm(
        func=g1_mdp.feet_swing_time,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
            ),
            "command_threshold": 0.10,
            "air_full_min": 0.25,
            "air_full_max": 0.45,
            "air_zero_min": 0.08,
            "air_zero_max": 0.65,
        },
    )
    rewards.feet_lateral_distance.weight = -5.0
    rewards.feet_clearance = RewTerm(
        func=g1_mdp.feet_clearance_flat_world,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
            ),
            "min_height": 0.025,
            "full_height": 0.075,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_air_time_balance = RewTerm(
        func=g1_mdp.feet_air_time_balance,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
            ),
        },
    )
    rewards.feet_air_time_variance = RewTerm(
        func=g1_mdp.air_time_variance_penalty,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
            ),
        },
    )
    rewards.feet_step_length_balance = RewTerm(
        func=g1_mdp.feet_step_length_balance,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
            ),
            "command_threshold": 0.10,
        },
    )
    rewards.joint_mirror = RewTerm(
        func=g1_mdp.joint_mirror_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    rewards.feet_step_width = RewTerm(
        func=g1_mdp.feet_step_width,
        weight=-5.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
            "max_distance": 0.40,
        },
    )
    rewards.feet_ground_parallel.weight = -1.0
    rewards.feet_parallel.weight = -0.5
    rewards.feet_slip.weight = -0.25
    rewards.feet_slide.weight = -0.8
    rewards.feet_contact_force.weight = -2.5e-4
    rewards.contact_momentum.weight = -2.5e-4
    rewards.feet_stumble.weight = -3.0
    rewards.feet_stumble.params["horizontal_ratio"] = 3.0

    # Remove stair-specific shaping and redundant/out-of-v1 terms.
    rewards.feet_air_time = None
    rewards.feet_distance_y = None
    rewards.feet_gait = None
    rewards.feet_air_vel = None
    rewards.feet_vel = None
    rewards.feet_acc = None
    rewards.feet_swing_height = None
    rewards.feet_stair_clearance = None
    rewards.support_force_z_axis = None
    rewards.feet_forward_impact = None
    rewards.feet_sole_on_tread = None
    rewards.feet_edge_penalty = None
    rewards.feet_support_ahead = None
    rewards.feet_trailing = None
    rewards.whole_body_dynamics = None
    rewards.reached_platform = None
    rewards.descent_progress = None
    # Not part of the requested flat shaping set; falls remain handled by
    # termination terms rather than duplicate reward penalties.
    rewards.undesired_contacts = None
    rewards.fall_body_contacts = None
    rewards.pelvis_contact = None
    rewards.stand_still = None


def _apply_g1_flat_reward_v3(cfg) -> None:
    """Large-stride flat walk: H2 yaw control plus dynamic step tracking."""
    # Start from the completed flat V1 gaits and override every V3 term.
    _apply_g1_flat_reward_v1(cfg)
    rewards = cfg.rewards

    # Direction and velocity tracking.
    rewards.tracking_lin_vel_x = RewTerm(
        func=g1_mdp.tracking_lin_vel_x,
        weight=10.0,
        params={
            "command_name": "base_velocity",
            "std": 0.25,
            "command_threshold": 0.05,
            "command_relative": False,
            "world_frame": False,
        },
    )
    rewards.forward_progress = RewTerm(
        func=g1_mdp.forward_progress,
        weight=5.0,
        params={"command_name": "base_velocity", "command_threshold": 0.05},
    )
    rewards.lin_vel_y = RewTerm(
        func=g1_mdp.lin_vel_y_l2,
        weight=-0.8,
        params={
            "command_name": "base_velocity",
            "world_frame": False,
            "linear": False,
            "deadband": 0.0,
            "max_value": None,
        },
    )
    rewards.flat_yaw = RewTerm(
        func=g1_mdp.flat_yaw_l1,
        weight=-8.0,
        params={"deadband": 0.05, "max_value": math.pi},
    )
    rewards.heading_tracking = RewTerm(
        func=g1_mdp.heading_tracking,
        weight=4.0,
        params={
            "command_name": "base_velocity",
            "std": 0.5,
            "command_threshold": 0.05,
            "use_target_heading": False,
        },
    )
    rewards.lateral_offset = RewTerm(
        func=g1_mdp.lateral_offset_l1,
        weight=-6.0,
        params={
            "command_name": "base_velocity",
            "deadband": 0.10,
            "max_value": 1.20,
            "command_threshold": 0.05,
        },
    )
    rewards.facing_travel = RewTerm(
        func=g1_mdp.facing_travel_direction,
        weight=-6.0,
        params={"min_speed": 0.15, "start_angle": math.pi / 2.0, "limit_angle": math.pi},
    )
    rewards.yaw_rate_penalty.weight = 0.0

    # Body posture and COM motion.
    rewards.base_height.weight = -10.0
    rewards.base_height.params["use_forward_drop"] = False
    rewards.base_linear_velocity.weight = -0.5
    rewards.base_angular_velocity.weight = -0.25
    rewards.flat_orientation.weight = -2.5
    rewards.com_sway = RewTerm(
        func=g1_mdp.com_sway_l2,
        weight=-0.5,
        params={
            "lateral_weight": 1.0,
            "foreaft_weight": 1.0,
            "vertical_weight": 1.0,
            "ema_alpha": 0.1,
            "max_value": 0.25,
        },
    )
    rewards.base_lateral_velocity = None
    rewards.base_lateral_acc = None
    rewards.base_acc = None

    # Gait, step length, clearance, and support.
    foot_sensor = SceneEntityCfg(
        "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
    )
    rewards.feet_step_length_tracking = RewTerm(
        func=g1_mdp.feet_step_length_tracking,
        weight=25.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.45,
            "min_step_length": 0.10,
            "max_step_length": 0.40,
            "std": 0.12,
            "command_threshold": 0.10,
        },
    )
    rewards.stance_leg_extension = RewTerm(
        func=g1_mdp.stance_leg_extension,
        weight=3.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_knee_angle": 0.20,
            "knee_angle_std": 0.15,
            "stance_phase_min": 0.20,
            "stance_phase_max": 0.80,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_clearance = RewTerm(
        func=g1_mdp.feet_clearance_flat_world,
        weight=8.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "min_clearance": 0.025,
            "target_clearance": 0.08,
            "height_std": 0.035,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_alternating = RewTerm(
        func=g1_mdp.feet_alternating,
        weight=3.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_swing_time = RewTerm(
        func=g1_mdp.feet_swing_time,
        weight=5.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "command_threshold": 0.10,
            "air_zero_min": 0.10,
            "air_full_min": 0.30,
            "air_full_max": 0.45,
            "air_zero_max": 0.65,
            "min_progress": 0.10,
        },
    )
    rewards.feet_single_stance.weight = 2.0
    rewards.feet_single_stance.params["target_time"] = 0.40
    rewards.feet_no_fly.weight = 0.5
    rewards.feet_no_fly.params["max_air_time"] = 0.60
    rewards.feet_contact_time.weight = 0.2
    rewards.feet_contact_time.params["threshold"] = 0.50
    rewards.feet_air_time_balance.weight = -0.2
    rewards.feet_step_length_balance.weight = -0.3
    rewards.feet_air_time_variance.weight = -0.2
    rewards.feet_air_time = None
    rewards.feet_gait = None
    rewards.feet_swing_height = None

    # Foot placement, alignment, and contacts.
    rewards.feet_lateral_distance.weight = -5.0
    rewards.feet_lateral_distance.params["min_distance"] = 0.18
    rewards.feet_step_width.weight = -5.0
    rewards.feet_step_width.params["max_distance"] = 0.40
    rewards.feet_ground_parallel.weight = -0.5
    rewards.feet_parallel.weight = -0.5
    rewards.feet_trailing = None
    rewards.feet_support_ahead = None
    rewards.feet_distance_y = None
    rewards.feet_slide.weight = -1.0
    rewards.feet_slip.weight = -0.25
    rewards.feet_stumble.weight = -3.0
    rewards.feet_stumble.params["horizontal_ratio"] = 3.0
    rewards.feet_contact_force.weight = -2.5e-4
    rewards.feet_contact_force.params["body_weight_scale"] = 1.0
    rewards.contact_momentum.weight = -2.5e-4
    rewards.feet_forward_impact = None
    rewards.feet_air_vel = None
    rewards.feet_vel = None
    rewards.feet_acc = None
    rewards.undesired_contacts = None
    rewards.fall_body_contacts = None
    rewards.pelvis_contact = None

    # Joint posture and dynamics.
    rewards.joint_leg_deviation.weight = -0.1
    rewards.joint_hip_pitch_deviation.weight = 0.0
    rewards.joint_mirror.weight = 0.0
    rewards.joint_waist_deviation.weight = -0.8
    rewards.joint_waist_vel.weight = -0.05
    rewards.joint_arm_deviation.weight = -0.05
    rewards.joint_vel.weight = -5.0e-4
    rewards.joint_acc.weight = -2.0e-7
    rewards.joint_torques.weight = -2.0e-5
    rewards.joint_power.weight = -1.5e-4
    rewards.joint_power_var = None

    # Action smoothness and hard joint safety stay enabled.
    rewards.action_rate.weight = -0.01
    rewards.action_rate2.weight = -0.005
    rewards.dof_pos_limits.weight = -10.0
    rewards.dof_vel_limits.weight = -10.0
    rewards.dof_vel_limits.params["soft_ratio"] = 0.75
    rewards.dof_tor_limits.weight = -10.0
    rewards.dof_tor_limits.params["soft_ratio"] = 0.75

    # Stair and whole-body dynamics terms remain off for the flat phase.
    for name in (
        "feet_stair_clearance",
        "feet_sole_on_tread",
        "feet_edge_penalty",
        "descent_progress",
        "reached_platform",
        "support_force_z_axis",
        "dynamic_floating_base",
        "whole_body_dynamics",
        "wbc_cmd_ddq",
        "stand_still",
        "feet_mirror_diff",
        "track_lin_vel_xy",
        "track_ang_vel_z",
        "track_forward_progress",
    ):
        if hasattr(rewards, name):
            setattr(rewards, name, None)


def _apply_g1_flat_reward_v4(cfg) -> None:
    """V4 long-cycle, long-stride continuation from V3 Strong.

    Initializes stage one. ``flat_v4_curriculum`` updates the staged terms to
    the final 30–50 cm / 1.33–2.0 s configuration after ~2000 and ~3000.
    """
    _apply_g1_flat_reward_v3(cfg)
    rewards = cfg.rewards
    foot_sensor = SceneEntityCfg(
        "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
    )

    rewards.feet_step_length_tracking = RewTerm(
        func=g1_mdp.feet_step_length_tracking,
        weight=35.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.60,
            "min_step_length": 0.15,
            "max_step_length": 0.25,
            "std": 0.12,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_short_step_penalty = RewTerm(
        func=g1_mdp.feet_short_step_penalty,
        weight=-5.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "min_step_length": 0.15,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_step_frequency_tracking = RewTerm(
        func=g1_mdp.feet_step_frequency_tracking,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.60,
            "min_step_length": 0.15,
            "max_step_length": 0.25,
            "frequency_std": 0.80,
            "frequency_ema_time": 2.0,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_gait = RewTerm(
        func=g1_mdp.feet_gait_phase_locked,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.60,
            "min_step_length": 0.15,
            "max_step_length": 0.25,
            "cycle_time_min": 1.0,
            "cycle_time_max": 1.2,
            "offset": (0.0, 0.5),
            "stance_ratio": 0.60,
            "command_threshold": 0.10,
            "sync_gain": 0.25,
        },
    )
    rewards.feet_single_stance.weight = 4.0
    rewards.feet_single_stance.params["target_time"] = 0.45
    rewards.feet_swing_time = RewTerm(
        func=g1_mdp.feet_swing_time,
        weight=6.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "command_threshold": 0.10,
            "air_zero_min": 0.20,
            "air_full_min": 0.45,
            "air_full_max": 0.65,
            "air_zero_max": 0.90,
            "min_progress": 0.0,
        },
    )
    rewards.feet_no_fly.weight = 1.0
    rewards.feet_no_fly.params["max_air_time"] = 1.10
    rewards.feet_clearance = RewTerm(
        func=g1_mdp.feet_clearance_flat_world,
        weight=10.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "min_clearance": 0.01,
            "target_clearance": 0.10,
            "height_std": 0.06,
            "dynamic_cycle_time": True,
            "target_step_time": 0.60,
            "min_step_length": 0.15,
            "max_step_length": 0.25,
            "stance_ratio": 0.60,
            "cycle_time_min": 1.0,
            "cycle_time_max": 1.2,
            "command_threshold": 0.10,
        },
    )
    rewards.stance_leg_extension.weight = 4.0
    rewards.feet_alternating.weight = 0.5
    rewards.feet_contact_time.weight = 0.0
    rewards.feet_step_length_balance.weight = -0.5
    rewards.feet_air_time_balance.weight = -0.2
    rewards.feet_air_time_variance.weight = 0.0


def _apply_g1_flat_reward_v4_1(cfg) -> None:
    """V4.1 Balance: stronger symmetry constraints while retaining V4 strides."""
    _apply_g1_flat_reward_v4(cfg)
    rewards = cfg.rewards
    foot_sensor = SceneEntityCfg(
        "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
    )
    rewards.feet_step_length_tracking.weight = 40.0
    rewards.feet_step_length_balance.weight = -3.0
    rewards.feet_air_time_balance = RewTerm(
        func=g1_mdp.feet_air_time_balance,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "max_air_time": 1.10,
        },
    )
    rewards.feet_air_time_variance = RewTerm(
        func=g1_mdp.air_time_variance_penalty_v41,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "command_threshold": 0.01,
            "min_scale": 0.10,
        },
    )
    rewards.feet_swing_time.weight = 8.0
    rewards.feet_gait.weight = 1.0
    rewards.feet_slide.weight = -2.0
    rewards.feet_slip.weight = -0.5


def _apply_g1_flat_reward_v4_2(cfg) -> None:
    """V4.2: debounced contacts, completed-swing scoring, dense cadence control."""
    _apply_g1_flat_reward_v4_1(cfg)
    rewards = cfg.rewards
    foot_sensor = SceneEntityCfg(
        "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
    )
    rewards.feet_step_length_tracking = RewTerm(
        func=g1_mdp.feet_step_length_tracking,
        weight=50.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.80,
            "min_step_length": 0.30,
            "max_step_length": 0.50,
            "std": 0.15,
            "command_threshold": 0.10,
            "use_debounced_contact": True,
        },
    )
    rewards.feet_swing_time = RewTerm(
        func=g1_mdp.feet_swing_time_completed,
        weight=10.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "air_zero_min": 0.0,
            "air_full_min": 0.55,
            "air_full_max": 0.75,
            "air_zero_max": 1.0,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_single_stance = RewTerm(
        func=g1_mdp.feet_single_stance_debounced,
        weight=6.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_time": 0.70,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_clearance.weight = 4.0
    rewards.feet_step_frequency_tracking = RewTerm(
        func=g1_mdp.feet_step_frequency_tracking,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.80,
            "min_step_length": 0.30,
            "max_step_length": 0.50,
            "frequency_std": 0.40,
            "frequency_ema_time": 2.0,
            "command_threshold": 0.10,
            "use_debounced_contact": True,
        },
    )
    rewards.feet_high_frequency_penalty = RewTerm(
        func=g1_mdp.feet_high_frequency_penalty,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.80,
            "min_step_length": 0.30,
            "max_step_length": 0.50,
            "frequency_ema_time": 1.0,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_gait = RewTerm(
        func=g1_mdp.feet_gait_phase_locked_v42,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.80,
            "min_step_length": 0.30,
            "max_step_length": 0.50,
            "cycle_time_min": 1.33,
            "cycle_time_max": 2.0,
            "offset": (0.0, 0.5),
            "stance_ratio": 0.60,
            "command_threshold": 0.10,
            "sync_gain": 0.05,
            "max_correction": 0.02,
        },
    )
    rewards.feet_short_step_penalty = RewTerm(
        func=g1_mdp.feet_short_step_penalty,
        weight=-10.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "min_step_length": 0.25,
            "command_threshold": 0.10,
            "use_debounced_contact": True,
            "require_alternation": False,
            "require_other_support": False,
        },
    )
    rewards.feet_swing_forward_tracking = RewTerm(
        func=g1_mdp.feet_swing_forward_tracking,
        weight=4.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": foot_sensor,
            "target_step_time": 0.80,
            "min_step_length": 0.30,
            "max_step_length": 0.50,
            "stance_ratio": 0.60,
            "cycle_time_min": 1.33,
            "cycle_time_max": 2.0,
            "position_std": 0.12,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_alternating.params["use_debounced_contact"] = True
    rewards.feet_no_fly.params.update(
        {"max_air_time": 1.10, "use_debounced_contact": True}
    )
    rewards.feet_overdue_penalty = RewTerm(
        func=g1_mdp.feet_overdue_penalty,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "max_step_interval": 1.25,
            "command_threshold": 0.10,
        },
    )
    rewards.feet_step_length_balance.params["use_debounced_contact"] = True
    rewards.feet_contact_time.weight = 0.0


@configclass
class RobotFlatEnvCfg(RobotRoughEnvCfg):
    """Flat-ground curriculum for learning a stable walking gait first."""

    def __post_init__(self):
        super().__post_init__()
        flat_max_speed = float(os.environ.get("G1_FLAT_MAX_SPEED", "0.5"))
        if not 0.2 <= flat_max_speed <= 0.5:
            raise ValueError(f"G1_FLAT_MAX_SPEED must be in [0.2, 0.5], got {flat_max_speed}")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None
        self.events.push_robot = None
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.2, flat_max_speed)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        pose = dict(self.events.reset_base.params["pose_range"])
        pose["yaw"] = (0.0, 0.0)
        self.events.reset_base.params["pose_range"] = pose
        self.observations.policy.enable_corruption = True


@configclass
class RobotFlatV3EnvCfg(RobotFlatEnvCfg):
    """From-scratch large-stride flat walk with a three-stage speed curriculum."""

    def __post_init__(self):
        super().__post_init__()
        final_max = float(os.environ.get("G1_V3_FINAL_MAX_SPEED", "1.0"))
        if not 0.5 <= final_max <= 1.0:
            raise ValueError(f"G1_V3_FINAL_MAX_SPEED must be in [0.5, 1.0], got {final_max}")
        self.commands.base_velocity.ranges.lin_vel_x = (0.2, 0.5)
        self.curriculum.lin_vel_cmd_levels = CurrTerm(
            func=g1_mdp.flat_speed_step_curriculum,
            params={
                "initial_min": 0.2,
                "initial_max": 0.5,
                "middle_min": 0.3,
                "middle_max": min(0.8, final_max),
                "final_min": 0.3,
                "final_max": final_max,
                "total_iterations": 5000,
                "steps_per_iteration": 24,
            },
        )


@configclass
class RobotFlatV4EnvCfg(RobotFlatV3EnvCfg):
    """Long-cycle, long-stride V4 continuation from V3 Strong."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.2, 0.5)
        self.curriculum.lin_vel_cmd_levels = None


@configclass
class RobotFlatV41EnvCfg(RobotFlatV4EnvCfg):
    """V4.1 Balance continuation with stronger left/right symmetry penalties."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.lin_vel_cmd_levels = None


@configclass
class RobotFlatV42EnvCfg(RobotFlatV41EnvCfg):
    """V4.2 contact-debounced, low-cadence flat training (scratch or resume)."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.lin_vel_cmd_levels = None


def _enable_mid360_lidar_reconstruction(cfg, profile_name: str = "mid360") -> None:
    """Replace the actor's privileged height map with reconstructed MID360 data."""
    profile = get_reconstructor_profile(profile_name)
    checkpoint = G1_LIDAR_RECON_CHECKPOINT
    if profile.name == "mid360s":
        checkpoint = G1_MID360S_CHECKPOINT
        prim_path = os.environ.get(
            "CTRLLAB_G1_MID360S_PRIM_PATH",
            f"{{ENV_REGEX_NS}}/Robot/{profile.mount_link}",
        )
    else:
        prim_path = G1_MID360_PRIM_PATH
    lidar_pattern = YuHbLidarPatternCfg(
        channels=profile.n_ch,
        vertical_fov_range=profile.vertical_fov,
        horizontal_fov_range=profile.horizontal_fov,
        # YuHbLidarPatternCfg removes the duplicated 360-degree endpoint after
        # ceil(span / resolution), so request n_az + 1 angular samples.
        horizontal_res=(profile.horizontal_fov[1] - profile.horizontal_fov[0]) / (profile.n_az + 1),
        origin=profile.mount_translation,
        box_min=(-0.55, -0.45 if profile.max_range <= 2.0 else -1.5, -0.65),
        box_max=(1.15 if profile.max_range <= 2.0 else profile.max_range, 0.45 if profile.max_range <= 2.0 else 1.5, 0.55),
        min_range=profile.min_range,
        max_range=profile.max_range,
        z_slices=9,
        rotation_rpy=profile.mount_rpy,
    )
    cfg.scene.lidar = RayCasterCfg(
        prim_path=prim_path,
        mesh_prim_paths=["/World/ground"],
        offset=RayCasterCfg.OffsetCfg(pos=profile.mount_translation),
        ray_alignment="base",
        pattern_cfg=lidar_pattern,
        max_distance=profile.max_range,
        debug_vis=False,
    )
    cfg.scene.lidar.update_period = cfg.decimation * cfg.sim.dt
    cfg.observations.policy.height_scanner = ObsTerm(
        func=reconstructed_mid360_height_scan,
        noise=Unoise(n_min=-0.02, n_max=0.02),
        clip=(-1.0, 1.0),
        scale=0.2,
        params={
            "sensor_cfg": SceneEntityCfg("lidar"),
            "checkpoint": checkpoint,
            "profile_name": profile.name,
        },
    )


@configclass
class RobotFlatMid360EnvCfg(RobotFlatEnvCfg):
    """Flat walking with a frozen MID360 terrain reconstructor in the actor."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self)


@configclass
class RobotFlatMid360SEnvCfg(RobotFlatEnvCfg):
    """G1 flat walking with the 32×448 MID-360S reconstructor profile."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


@configclass
class RobotFlatMid360SV3EnvCfg(RobotFlatV3EnvCfg):
    """From-scratch G1 V3 large-stride walk with MID-360S reconstruction."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


@configclass
class RobotFlatMid360SV4EnvCfg(RobotFlatV4EnvCfg):
    """V4 long-cycle long-stride flat walk with MID-360S reconstruction."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


@configclass
class RobotFlatMid360SV41EnvCfg(RobotFlatV41EnvCfg):
    """V4.1 Balance with MID-360S reconstruction."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


@configclass
class RobotFlatMid360SV42EnvCfg(RobotFlatV42EnvCfg):
    """V4.2 with MID-360S reconstruction."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


# PIM Table I has no separate progress, gait-phase, or fall-contact rewards.
# Stair clearance and the edge penalty stay: section IV-B says a foot that
# lands on the nosing jams, and one that lands short loses balance.
_REWARDS_ABSENT_FROM_PIM = (
    "forward_progress",
    "lin_vel_y",
    "base_lateral_acc",
    "base_acc",
    "joint_power_var",
    "feet_air_time",
    "feet_single_stance",
    "feet_distance_y",
    "feet_gait",
    "feet_contact_time",
    "feet_air_time_variance",
    "feet_air_vel",
    "feet_slide",
    "feet_vel",
    "feet_acc",
    "feet_swing_height",
    "support_force_z_axis",
    "undesired_contacts",
    "fall_body_contacts",
    "pelvis_contact",
    "stand_still",
)


def _drop_rewards_absent_from_pim(cfg) -> None:
    for name in _REWARDS_ABSENT_FROM_PIM:
        if getattr(cfg.rewards, name, None) is not None:
            setattr(cfg.rewards, name, None)


def _apply_stair_rewards(cfg) -> None:
    """Stair rewards after the PIM drop.

    PIM's tracking weight is 1, so its orientation weight of -1.25 is large
    next to the task. This task's tracking weight is 8, and -1.25 then lets a
    25 degree lean cost about 0.2/s. -2.5 makes that lean cost about 0.45/s
    and still leaves room to lean onto a step. The paper's body-height weight
    is +0.1, which pays for leaving the target, so the height penalty stays a
    penalty at the rough-terrain weight. The fixed base-frame clearance target
    of -0.70 m is the flat-ground high kick; the swing target is the upcoming
    step. Whole-body dynamics is the quadruped floating-base residual:
    measured base and joint acceleration, then the squared base residual plus
    0.1 of the squared joint residual. The quadruped uses -5e-5. On this
    robot that cost about 4.6/s and cancelled tracking, so the weight is -2e-6.
    """
    cfg.rewards.tracking_lin_vel_x.params.update(
        {
            "command_relative": False,
            "relative_weight": 1.0,
            "min_command_speed": 0.15,
            "world_frame": False,
        }
    )
    # Reward the fraction of the forward command achieved, capped at one.
    cfg.rewards.forward_progress = RewTerm(
        func=g1_mdp.forward_progress,
        weight=4.0,
        params={"command_name": "base_velocity", "command_threshold": 0.05},
    )
    # Lateral command is zero. The term is the world-frame side speed, so a
    # turned robot walking along the stairs is not punished, but drift off the
    # flight is. Linear past 5 cm/s: a 0.1 m/s drift costs 2.5/s, and the cap
    # keeps a stumble from swamping the return.
    cfg.rewards.lin_vel_y = RewTerm(
        func=g1_mdp.lin_vel_y_l2,
        weight=-0.8,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.05,
            "world_frame": False,
            "deadband": 0.0,
            "linear": False,
            "max_value": None,
        },
    )
    # Linear past the deadband, steep enough that the 0.8 m drift on the
    # 2.4 m flight costs about 2.7/s. The slope continues out to 1.2 m, past
    # the edge of that flight. Worst case is 4.8/s, now 7.2/s.
    cfg.rewards.lateral_offset = RewTerm(
        func=g1_mdp.lateral_offset_l1,
        weight=-6.0,
        params={
            "command_name": "base_velocity",
            "deadband": 0.10,
            "max_value": 1.2,
            "command_threshold": 0.05,
        },
    )
    # About 3 degrees is free. Ten degrees costs about 1/s, and the slope
    # stays constant out to 0.6 rad. Worst case is 4.8/s.
    # Face yaw is free. The walk is still scored in the stair frame, so a
    # sideways body that keeps moving along +x is not punished for its face.
    cfg.rewards.flat_yaw = RewTerm(
        func=g1_mdp.flat_yaw_l1,
        weight=-8.0,
        params={"deadband": 0.05, "max_value": math.pi},
    )
    # A riser strike pushes the foot backward. 100 N above 0.2 body weight
    # costs 2/s. Ordinary push-off points the other way and is not counted.
    cfg.rewards.feet_forward_impact = RewTerm(
        func=g1_mdp.feet_forward_impact,
        weight=-0.02,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
            "threshold_scale": 0.2,
        },
    )
    cfg.rewards.flat_orientation.weight = -2.5
    cfg.rewards.base_angular_velocity.weight = -0.25
    cfg.rewards.base_height.weight = -5.0
    # The higher foot stays the reference on flat ground and on the way up.
    # A tread within 0.45 m and at least 5 cm lower becomes the reference, so
    # the pelvis can drop onto that step instead of pitching to reach it.
    cfg.rewards.base_height.params["target_height"] = 0.946
    cfg.rewards.base_height.params["use_forward_drop"] = True
    # Whole-body COM rock. All axes use an EMA high-pass so steady climbing
    # (including stair rise) is free and oscillation is not. 0.2 m/s of AC on
    # one axis costs 0.32/s.
    cfg.rewards.com_sway = RewTerm(
        func=g1_mdp.com_sway_l2,
        weight=-8.0,
        params={
            "lateral_weight": 1.0,
            "foreaft_weight": 1.0,
            "vertical_weight": 1.0,
            "ema_alpha": 0.1,
            "max_value": 0.25,
        },
    )
    cfg.rewards.joint_leg_deviation.weight = -0.3
    cfg.rewards.joint_leg_deviation.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"]
    )
    # Straight-leg hip pitch, same weight as the flat run.
    cfg.rewards.joint_hip_pitch_deviation = RewTerm(
        func=g1_mdp.joint_deviation_l2,
        weight=-0.4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_pitch_joint"])},
    )
    # Keep waist unlocked; raise cost so torso twist is not a free DOF.
    # At 1 rad/s on all three: deviation ~1.5/s, vel ~0.9/s (was 0.25 / 0.15).
    cfg.rewards.joint_waist_deviation.weight = -1.5
    cfg.rewards.joint_waist_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_WAIST_JOINT_NAMES)},
    )
    cfg.rewards.joint_arm_deviation.weight = -0.1
    cfg.rewards.action_rate.weight = -0.01
    cfg.rewards.action_rate2.weight = -0.01
    cfg.rewards.feet_clearance = None
    cfg.rewards.feet_swing_height = None
    # Keep swing air-time window (0.20–1.0 s full); drop tread height targets
    # (climb tread+clearance / descend +≈2 cm) via use_height_target=False.
    cfg.rewards.feet_stair_clearance.weight = 2.0
    cfg.rewards.feet_stair_clearance.params["use_height_target"] = False
    cfg.rewards.feet_no_fly.params["max_air_time"] = 1.20
    # The head is fixed on the torso, so the root forward axis is the facing.
    # Nothing through 90 degrees. Past that it rises, and weight 6 costs 6/s
    # when the face points opposite the travel.
    cfg.rewards.facing_travel = RewTerm(
        func=g1_mdp.facing_travel_direction,
        weight=-6.0,
        params={"min_speed": 0.15, "start_angle": 1.5708, "limit_angle": 3.1416},
    )
    # DISABLED (marked, not deleted): tread/edge/support foot placement cluster.
    # Was: feet_sole_on_tread = −5 (support sole on tread, tol 2.5 cm / r 8 cm).
    # cfg.rewards.feet_sole_on_tread = RewTerm(
    #     func=g1_mdp.feet_sole_on_tread,
    #     weight=-5.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
    #         "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
    #         "support_tol": 0.025,
    #         "match_radius": 0.08,
    #     },
    # )
    cfg.rewards.feet_sole_on_tread = None
    # Inverted-pendulum COM residual: foot forces ↔ m a_com (linear only).
    # Scale differs from the old generalized ``M ddq`` term; retune from
    # Episode_Reward/whole_body_dynamics (~0.2/s was the previous target).
    cfg.rewards.whole_body_dynamics = RewTerm(
        func=g1_mdp.dynamic_com_momentum_l2,
        weight=-2.0e-6,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=G1_FOOT_BODY_NAMES,
                preserve_order=True,
            ),
        },
    )
    # Mechanical power stays at the previous stair weight. Torque squared
    # is a third higher, so holding a squat costs more current.
    cfg.rewards.joint_power.weight = -1.5e-4
    cfg.rewards.joint_torques.weight = -2.0e-5
    # DISABLED (marked, not deleted): was feet_edge_penalty = −4 with stair foot box.
    # cfg.rewards.feet_edge_penalty.weight = -4.0
    # cfg.rewards.feet_edge_penalty.params.update(
    #     {
    #         "foot_x_range": (-0.07, 0.10),
    #         "foot_y_range": (-0.04, 0.04),
    #     }
    # )
    cfg.rewards.feet_edge_penalty = None
    cfg.rewards.feet_stumble.weight = -3.0
    cfg.rewards.feet_stumble.params["horizontal_ratio"] = 3.0
    cfg.rewards.feet_step_width = RewTerm(
        func=g1_mdp.feet_step_width,
        weight=-5.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
            "max_distance": 0.45,
        },
    )
    # DISABLED (marked, not deleted): was feet_support_ahead = −6
    # (longitudinal ±2 m open; lateral ±0.08 m on stance).
    # cfg.rewards.feet_support_ahead = RewTerm(
    #     func=g1_mdp.feet_support_ahead,
    #     weight=-6.0,
    #     params={
    #         "command_name": "base_velocity",
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
    #         "max_forward_x": 2.0,
    #         "max_rear_x": 2.0,
    #         "max_lateral_y": 0.08,
    #         "command_threshold": 0.1,
    #     },
    # )
    cfg.rewards.feet_support_ahead = None
    # Support time and foot slide, same weights as the flat run. The PIM drop
    # removes both; stair clearance stays the swing term.
    cfg.rewards.feet_contact_time = RewTerm(
        func=g1_mdp.feet_contact_time,
        weight=0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
            "command_name": "base_velocity",
            "threshold": 0.45,
        },
    )
    cfg.rewards.feet_slide = RewTerm(
        func=g1_mdp.feet_slide,
        weight=-0.8,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=G1_FOOT_BODY_NAMES, preserve_order=True),
        },
    )
    # Half of the columns (three upright pyramids plus the straight descent)
    # spawn on a high landing. Standing at the lip survived to the time limit
    # with a full return, so the descent itself was never worth much. Reward
    # the drop below the spawn landing, capped at one full flight, and keep it
    # only while the body is upright so folding over the edge earns nothing.
    cfg.rewards.descent_progress = RewTerm(
        func=g1_mdp.descent_drop,
        weight=6.0,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "stand_height": 0.946,
            "max_drop": 0.9,
            "upright_z": -0.90,
            "min_forward": 0.3,
        },
    )


def _set_stair_terminations(cfg) -> None:
    """End a collapse, and still let a riser brush finish the step.

    The shared limits are 43 degrees, 1 N on the pelvis, and 0.08 s of torso
    contact. Those trip on the first step. 46 degrees still ends a kneel.
    Pelvis force stays at 50 N. At 20 N an 8 cm climb ended when the pelvis
    brushed the step, and the policy then drove the pelvis into the ground.
    Torso contact of 0.2 s ends a fall. Knee, hip, and arm contact of 0.5 s
    still allows the foot to scrape a riser, but it must also reach 30 N: the
    two thigh links brushing past each other reads 2-10 N for longer than that
    on flat ground, with the pelvis upright, and used to end the episode.
    """
    cfg.terminations.bad_orientation.params["limit_angle"] = 0.80
    cfg.terminations.base_contact.params["threshold"] = 50.0
    cfg.terminations.fall_body_contact.params["threshold"] = 0.20
    cfg.terminations.contact_out_of_time.params["threshold"] = 0.50
    cfg.terminations.contact_out_of_time.params["min_force"] = 30.0
    # Standing at the lip of a landing used to last the whole episode and still
    # count as alive for promotion. On a tile that spawns on a high landing,
    # 4 s in the pelvis has to be 0.25 m forward of the spawn. The first riser
    # is 1.2 m out, so hesitation before the edge is fine.
    cfg.terminations.descent_stall = DoneTerm(
        func=g1_mdp.descent_stall,
        params={"min_forward": 0.25, "min_time": 4.0},
    )


def _use_flat_terminations(cfg) -> None:
    """Tilt and contact limits from the flat task.

    The stair helper widens these so a riser brush can finish. This run keeps
    the flat cutoffs: 43 degrees, 1 N on the pelvis, 0.08 s of torso contact,
    and 0.25 s of hip, knee, or arm contact that also reaches 30 N.
    """
    cfg.terminations.bad_orientation.params["limit_angle"] = 0.75
    cfg.terminations.base_contact.params["threshold"] = 1.0
    cfg.terminations.fall_body_contact.params["threshold"] = 0.08
    cfg.terminations.contact_out_of_time.params["threshold"] = 0.25
    cfg.terminations.contact_out_of_time.params["min_force"] = 30.0


def _align_velocity_commands_with_flat(cfg) -> None:
    """Flat's finished command box, frozen. Neither command curriculum runs.

    vx (−1, 1.2), vy ±0.25, yaw ±0.8, heading ±π. Three quarters track a
    heading, and heading tracking pays for it. Forward and side speed are
    scored on the body, the way that policy was trained.
    """
    cmd = cfg.commands.base_velocity
    cmd.heading_command = True
    cmd.rel_standing_envs = 0.05
    cmd.rel_heading_envs = 0.75
    cmd.resampling_time_range = (10.0, 10.0)
    cmd.ranges.lin_vel_x = (-1.0, 1.2)
    cmd.ranges.lin_vel_y = (-0.25, 0.25)
    cmd.ranges.ang_vel_z = (-0.8, 0.8)
    cmd.ranges.heading = (-math.pi, math.pi)
    cfg.curriculum.lin_vel_cmd_levels = None
    cfg.curriculum.ang_vel_cmd_levels = None
    cfg.rewards.tracking_lin_vel_x.params["world_frame"] = False
    cfg.rewards.tracking_lin_vel_x.params["command_relative"] = False
    cfg.rewards.lin_vel_y.weight = -0.8
    cfg.rewards.lin_vel_y.params.update(
        {
            "world_frame": False,
            "linear": False,
            "deadband": 0.0,
            "max_value": None,
        }
    )
    cfg.rewards.heading_tracking.weight = 4.0



@configclass
class RobotStairsEnvCfg(RobotRoughEnvCfg):
    """Straight climbs, straight descents, and flat ground. Row 0 is flat."""


    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIR_STRAIGHT_TERRAINS_CFG
        # Start on the flat row. Promotion is 15 s alive and 4 m of travel
        # on the 6 m tile. The next rows keep one flat column beside the
        # climbs and descents. Dying in under 2 s moves the robot down.
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.terrain_generator.curriculum = True
        # Arms open through the upper-body curriculum. The waist is unlocked:
        # action scale follows the same ramp, and the joint limits stay open.
        # joint_waist_vel in _apply_stair_rewards damps torso sway.
        self.curriculum.upper_body_action.params["lock_waist"] = False
        # A resumed stair policy already has the arms open. The step counter
        # starts at 0 in a new process, which would close them again.
        if os.environ.get("G1_UPPER_BODY_OPEN") == "1":
            self.curriculum.upper_body_action.params["open_after_steps"] = -1
            self.curriculum.upper_body_action.params["full_after_steps"] = 0
        self.events.lock_waist = None
        self.curriculum.terrain_levels.params = {
            "move_up_ratio": 0.75,
            "move_down_ratio": 0.10,
            "walk_distance_ratio": 4.0 / 6.0,
        }
        # Stay facing the flight at spawn. The command box itself is the flat one.
        pose = dict(self.events.reset_base.params["pose_range"])
        pose["yaw"] = (0.0, 0.0)
        self.events.reset_base.params["pose_range"] = pose
        _drop_rewards_absent_from_pim(self)
        _apply_stair_rewards(self)
        _set_stair_terminations(self)
        _use_flat_terminations(self)
        _align_velocity_commands_with_flat(self)


@configclass
class RobotStairsMid360EnvCfg(RobotStairsEnvCfg):
    """Stair curriculum with reconstructed MID360 terrain in the actor."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self)


@configclass
class RobotStairsMid360SEnvCfg(RobotStairsEnvCfg):
    """G1 stairs with the 32×448 MID-360S reconstructor profile."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


@configclass
class RobotStairsPlayEnvCfg(RobotRoughPlayEnvCfg):
    """Play environment for the straight stair curriculum."""


    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIR_STRAIGHT_TERRAINS_CFG
        # Sample the same stair generator used for training.
        self.scene.terrain.max_init_terrain_level = 1
        self.scene.terrain.terrain_generator.curriculum = True
        self.curriculum.terrain_levels = None
        pose = dict(self.events.reset_base.params["pose_range"])
        pose["yaw"] = (0.0, 0.0)
        self.events.reset_base.params["pose_range"] = pose
        _drop_rewards_absent_from_pim(self)
        _apply_stair_rewards(self)
        _set_stair_terminations(self)
        _use_flat_terminations(self)
        _align_velocity_commands_with_flat(self)
        # A new play process starts the step counter at 0, which would close
        # the waist and arms. This run finished with them fully open.
        self.curriculum.upper_body_action.params["lock_waist"] = False
        self.curriculum.upper_body_action.params["open_after_steps"] = -1
        self.curriculum.upper_body_action.params["full_after_steps"] = 0
        self.events.lock_waist = None
        # Velocity-arrow debug markers crash in the viewer: arrow scale and the
        # command tensor end up on different devices.
        self.commands.base_velocity.debug_vis = False


@configclass
class RobotStairsMid360PlayEnvCfg(RobotStairsPlayEnvCfg):
    """Play environment for the MID360-aware stair policy."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self)


@configclass
class RobotStairsMid360SPlayEnvCfg(RobotStairsPlayEnvCfg):
    """Play environment for the G1 MID-360S stair policy."""

    def __post_init__(self):
        super().__post_init__()
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")
