"""Unitree G1 universal foot-motion + natural arm-swing objectives with MID-360S vision.

Ported from H2 ``universal_env_cfg.py`` and completed with the real-robot
MID-360S visual terrain reconstruction pipeline so trained policies export
directly via ``scripts/deploy/export_g1_mid360s.py``.
"""
from __future__ import annotations

import math
import os

import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .assets import G1_FOOT_BODY_NAMES
from .balanced_env_cfg import RobotBalancedFlatEnvCfg
from .config.terrain_cfg import (
    G1_BISHE_ROUGH_TERRAINS_CFG,
    G1_RAT_GUARD_STEP_OVER_TERRAINS_CFG,
)
from .mdp import rewards as g1_rewards
from .mdp import universal_rewards as universal
from .mdp.curriculums import terrain_levels_lifetime
from .robot_env_cfg import _enable_mid360_lidar_reconstruction


@configclass
class RobotUniversalEnvCfg(RobotBalancedFlatEnvCfg):
    """Cost-driven G1 foot motion: StepCost + FootTerrainCost without gait templates."""

    def __post_init__(self):
        super().__post_init__()
        # Inherit the balanced policy interface, omnidirectional command curriculum,
        # and torso/arm priors. No terrain labels or fixed stride templates.
        r = self.rewards
        sensor = SceneEntityCfg(
            "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
        )
        feet = SceneEntityCfg("robot", body_names=G1_FOOT_BODY_NAMES, preserve_order=True)
        r.step_cost = RewardTermCfg(
            func=universal.StepCost,
            weight=-1.0,
            params=dict(
                sensor_cfg=sensor,
                command_name="base_velocity",
                step_cost=0.035,
                timing_cost=0.025,
                air_window=r.feet_air_time.params["bounds"],
                contact_window=r.feet_contact_time.params["bounds"],
            ),
        )
        # Retain the wide timing windows inside StepCost, remove the two event bonuses.
        r.feet_air_time = None
        r.feet_contact_time = None
        # Local geometric sole support replaces the world-horizontal sole prior.
        r.feet_ground_parallel = None
        r.foot_terrain_cost = RewardTermCfg(
            func=universal.FootTerrainCost,
            weight=-1.0,
            params=dict(
                asset_cfg=feet,
                sensor_cfg=sensor,
                # Privileged simulator height grid for exact clearance/support supervision;
                # in the MID-360S task the actor only sees the reconstructed heightmap.
                terrain_cfg=SceneEntityCfg("height_scanner"),
                command_name="base_velocity",
                margin=0.04,
                support_tol=0.015,
                lookahead=0.04,
                clearance_weight=1.2,
                support_weight=0.6,
            ),
        )
        r.joint_hip_pitch_deviation.weight = -0.15


@configclass
class RobotUniversalArmEnvCfg(RobotUniversalEnvCfg):
    """Preserve the universal gait and allow transient arm swing in either direction."""

    def __post_init__(self):
        super().__post_init__()
        # G1 hand links are ``left_rubber_hand`` / ``right_rubber_hand``.
        # Default standing FK places each hand ~+0.024 m ahead of shoulder_pitch_link,
        # centered comfortably inside [-0.04, +0.08] m.
        arms = SceneEntityCfg(
            "robot",
            preserve_order=True,
            body_names=[
                "torso_link",
                "left_shoulder_pitch_link",
                "right_shoulder_pitch_link",
                "left_rubber_hand",
                "right_rubber_hand",
            ],
        )
        self.rewards.arm_swing_center = RewardTermCfg(
            func=universal.ArmSwingCenter,
            weight=-16.0,
            params=dict(
                asset_cfg=arms,
                command_name="base_velocity",
                tau=0.5,
                lower=-0.04,
                upper=0.08,
            ),
        )


@configclass
class RobotUniversalArmMid360SEnvCfg(RobotUniversalArmEnvCfg):
    """Deployment-ready G1 Universal-Arm policy with MID-360S visual reconstruction.

    - Actor heightmap input: live 32x448 MID-360S ``LidarTerrainReconstructor``
      (supports joint vision fine-tuning via ``G1_JOINT_VISION_TRAIN=1``).
    - Critic heightmap & ``FootTerrainCost``: privileged simulator ``height_scanner``.
    - Keeps real-robot domain randomization (friction, PD/strength, pushes, obs noise).
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = True
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


@configclass
class RobotUniversalArmMid360SPlayEnvCfg(RobotUniversalArmMid360SEnvCfg):
    """Evaluation / playback config for the G1 MID-360S Universal-Arm policy."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.base_velocity.debug_vis = False
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None
        self.curriculum.upper_body_action.params["open_after_steps"] = -1
        self.curriculum.upper_body_action.params["full_after_steps"] = 0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


@configclass
class RobotUniversalArmRoughMid360SEnvCfg(RobotUniversalArmMid360SEnvCfg):
    """Stage 3: 7-in-1 multi-terrain Universal-Arm policy with live MID-360S vision.

    Resumes from the converged Stage 2 flat policy and expands across:
    up/down pyramid stairs (1-16 cm), random grid boxes (2.5-10 cm),
    random uniform rough ground (1-6 cm), up/down slopes (0-21.8 deg), and flat.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = G1_BISHE_ROUGH_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 9
        # Triangle-mesh terrains have zero thickness: G1 sole bottom is ~0.842 m
        # below pelvis at default pose, so spawn at z=0.90 m (~5.8 cm clearance)
        # so feet always drop cleanly onto the mesh instead of clipping underneath.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.90)
        # Stage 3.7: realistic real-robot all-terrain command box (eliminates
        # adversarial -1.0 m/s backward sprinting on 16 cm stairs while keeping
        # full forward climbing, gentle backing, sidestep, and turning).
        cmd = self.commands.base_velocity
        cmd.limit_ranges.lin_vel_x = (-0.4, 0.9)
        cmd.limit_ranges.lin_vel_y = (-0.15, 0.15)
        cmd.limit_ranges.ang_vel_z = (-0.6, 0.6)
        if os.environ.get("G1_START_FULL_CMD") == "1":
            cmd.ranges.lin_vel_x = cmd.limit_ranges.lin_vel_x
            cmd.ranges.lin_vel_y = cmd.limit_ranges.lin_vel_y
            cmd.ranges.ang_vel_z = cmd.limit_ranges.ang_vel_z
        self.curriculum.terrain_levels = CurriculumTermCfg(
            func=terrain_levels_lifetime,
            params={
                "move_up_ratio": 0.90,
                "move_down_ratio": 0.50,
                "walk_distance_ratio": 0.45,
                "hold_max_level": True,
            },
        )
        # Stage 3.8 (Option 2 + Sim-to-Real Robustness):
        # Revert Stage 3.7's over-damped smoothness weights back to Stage 3.6
        # (model_8495.pt) agile defaults so 16 cm stair climbing never hesitates,
        # keeping only a mild feet_both_air nudge (-5.0 -> -6.5) to trim descent
        # drop-offs, plus strong sim-to-real domain randomization (no new rewards).
        sensor = SceneEntityCfg(
            "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
        )
        self.rewards.feet_forward_impact = RewardTermCfg(
            func=g1_rewards.feet_forward_impact,
            weight=-0.02,
            params={
                "sensor_cfg": sensor,
                "asset_cfg": SceneEntityCfg("robot"),
                "threshold_scale": 0.15,
            },
        )
        self.rewards.feet_stumble.weight = -3.5
        self.rewards.feet_stumble.params["horizontal_ratio"] = 2.0
        self.rewards.foot_terrain_cost.params.update(
            margin=0.07,
            lookahead=0.12,
            lookahead_steps=3,
            max_lookahead_dist=0.16,
            clearance_weight=2.0,
            support_weight=2.0,
            edge_weight=1.5,
            edge_tol=0.030,
            stance_delay=0.0,
        )
        self.rewards.feet_both_air.weight = -6.5
        # Allow natural forward/backward torso pitch adaptation on steep slopes & stairs.
        self.rewards.torso_pitch.params["backward"] = math.radians(6)
        self.rewards.torso_pitch.params["forward"] = math.radians(12)

        # Sim-to-real robustness domain randomization (slippery treads, ±15%
        # actuator/PD variance, -1..+3 kg torso payload, stronger/more frequent
        # pushes, and slightly randomized initial stance).
        self.events.physics_material.params["static_friction_range"] = (0.25, 1.25)
        self.events.physics_material.params["dynamic_friction_range"] = (0.25, 1.25)
        self.events.add_motor_pd_and_motor_strength.params.update(
            stiffness_distribution_params=(0.85, 1.15),
            damping_distribution_params=(0.85, 1.15),
            motor_strength_distribution_params=(0.85, 1.15),
        )
        self.events.add_base_mass = EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "mass_distribution_params": (-1.0, 3.0),
                "operation": "add",
            },
        )
        self.events.push_robot.interval_range_s = (6.0, 10.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.40, 0.40),
            "y": (-0.35, 0.35),
            "z": (-0.05, 0.05),
        }
        self.events.reset_robot_joints.params["position_range"] = (0.90, 1.10)


@configclass
class RobotUniversalArmRoughMid360SPlayEnvCfg(RobotUniversalArmRoughMid360SEnvCfg):
    """Evaluation / playback config for the G1 7-in-1 multi-terrain MID-360S policy."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.max_init_terrain_level = 5
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.base_velocity.debug_vis = False
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None
        self.curriculum.upper_body_action.params["open_after_steps"] = -1
        self.curriculum.upper_body_action.params["full_after_steps"] = 0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


@configclass
class RobotUniversalArmRatGuardMid360SEnvCfg(RobotUniversalArmRoughMid360SEnvCfg):
    """Rodent-guard (挡鼠板) step-over curriculum: 2 cm -> 20 cm with MID-360S vision.

    Starts at Row 0 (2 cm plates) and promotes +2 cm per curriculum level up to
    20 cm (Row 9) once the robot walks forward (+x) across >= 3 consecutive plates.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = G1_RAT_GUARD_STEP_OVER_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.90)

        # Spawn facing +x toward the plates with gentle yaw/xy randomization.
        pose = dict(self.events.reset_base.params["pose_range"])
        pose["x"] = (-0.25, 0.25)
        pose["y"] = (-0.50, 0.50)
        pose["yaw"] = (-0.15, 0.15)
        self.events.reset_base.params["pose_range"] = pose

        # Forward-dominant command box so the policy repeatedly steps over all 4 plates.
        cmd = self.commands.base_velocity
        cmd.rel_standing_envs = 0.02
        cmd.rel_heading_envs = 0.85
        cmd.heading_command = True
        cmd.ranges.lin_vel_x = (0.20, 0.70)
        cmd.ranges.lin_vel_y = (-0.10, 0.10)
        cmd.ranges.ang_vel_z = (-0.30, 0.30)
        cmd.ranges.heading = (-0.25, 0.25)
        cmd.limit_ranges.lin_vel_x = (0.15, 0.80)
        cmd.limit_ranges.lin_vel_y = (-0.15, 0.15)
        cmd.limit_ranges.ang_vel_z = (-0.40, 0.40)
        cmd.limit_ranges.heading = (-0.25, 0.25)

        # Promote only on +x forward progress (4.8 m crosses 3 of the 4 plates).
        self.curriculum.terrain_levels = CurriculumTermCfg(
            func=terrain_levels_lifetime,
            params={
                "move_up_ratio": 0.90,
                "move_down_ratio": 0.50,
                "walk_distance_ratio": 0.48,
                "forward_only": True,
                "hold_max_level": True,
            },
        )

        # Higher swing clearance + longer forward lookahead so feet lift cleanly
        # over thin 5 cm x 20 cm plates instead of grazing or landing on the blade.
        self.rewards.foot_terrain_cost.params.update(
            margin=0.08,
            lookahead=0.14,
            lookahead_steps=4,
            max_lookahead_dist=0.20,
            clearance_weight=2.5,
            support_weight=2.0,
            edge_weight=1.5,
            edge_tol=0.030,
            stance_delay=0.0,
        )


@configclass
class RobotUniversalArmRatGuardMid360SPlayEnvCfg(RobotUniversalArmRatGuardMid360SEnvCfg):
    """Evaluation / playback config for the G1 2-20 cm rodent-guard step-over policy."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.max_init_terrain_level = 9
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.base_velocity.debug_vis = False
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None
        self.curriculum.upper_body_action.params["open_after_steps"] = -1
        self.curriculum.upper_body_action.params["full_after_steps"] = 0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
