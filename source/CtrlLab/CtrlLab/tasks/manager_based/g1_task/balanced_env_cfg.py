"""Flat-first balanced baseline for Unitree G1 universal-arm locomotion.

Ported from H2 ``balanced_env_cfg.py`` and adapted to G1 physical geometry:
- Standing pelvis height above ankle roll link: ``G1_STANCE_HEIGHT`` (0.751 m)
- Step width band: [0.14, 0.38] m (G1 hip spacing ~0.23 m)
- Per-joint soft torque limits based on G1 actuator effort limits (5..139 N·m)
- Relaxed swing/stance timing windows scaled for G1 leg length
"""
from __future__ import annotations

import math
import os

import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .assets import (
    G1_BASE_BODY_NAMES,
    G1_FALL_CONTACT_BODY_NAMES,
    G1_FOOT_BODY_NAMES,
    G1_STANCE_HEIGHT,
)
from .mdp import balanced_rewards as balanced
from .mdp.curriculums import ang_vel_cmd_levels, lin_vel_cmd_levels
from .robot_env_cfg import RobotStairsEnvCfg, _enable_mid360_lidar_reconstruction


@configclass
class RobotBalancedFlatEnvCfg(RobotStairsEnvCfg):
    """Same G1 robot/observations/PPO interface; omnidirectional flat overrides."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None

        # Omnidirectional flat command curriculum including turning and standing.
        cmd = self.commands.base_velocity
        cmd.rel_standing_envs = 0.05
        cmd.rel_heading_envs = 0.75
        cmd.heading_command = True
        cmd.ranges.lin_vel_x = (-0.1, 0.3)
        cmd.ranges.lin_vel_y = (-0.08, 0.08)
        cmd.ranges.ang_vel_z = (-0.3, 0.3)
        cmd.ranges.heading = (-math.pi, math.pi)
        cmd.limit_ranges.lin_vel_x = (-1.0, 1.2)
        cmd.limit_ranges.lin_vel_y = (-0.25, 0.25)
        cmd.limit_ranges.ang_vel_z = (-0.8, 0.8)
        cmd.limit_ranges.heading = (-math.pi, math.pi)
        # When resuming Stage 2 from a converged Stage 1 checkpoint, optionally
        # preserve the full omnidirectional command box immediately.
        if os.environ.get("G1_START_FULL_CMD") == "1":
            cmd.ranges.lin_vel_x = cmd.limit_ranges.lin_vel_x
            cmd.ranges.lin_vel_y = cmd.limit_ranges.lin_vel_y
            cmd.ranges.ang_vel_z = cmd.limit_ranges.ang_vel_z
            cmd.ranges.heading = cmd.limit_ranges.heading

        pose = dict(self.events.reset_base.params["pose_range"])
        pose["yaw"] = (-math.pi, math.pi)
        self.events.reset_base.params["pose_range"] = pose

        # Expand command box when tracking stays above 80% of weight.
        self.curriculum.lin_vel_cmd_levels = CurriculumTermCfg(
            func=lin_vel_cmd_levels,
            params={"reward_term_name": "track_lin_vel_xy"},
        )
        self.curriculum.ang_vel_cmd_levels = CurriculumTermCfg(
            func=ang_vel_cmd_levels,
            params={"reward_term_name": "heading_tracking"},
        )
        self.curriculum.upper_body_action.params.update(
            open_after_steps=0, full_after_steps=48000, lock_waist=False
        )
        # A resumed policy already has the arms open. The step counter starts
        # at 0 in a new process, which would close them again.
        if os.environ.get("G1_UPPER_BODY_OPEN") == "1":
            self.curriculum.upper_body_action.params["open_after_steps"] = -1
            self.curriculum.upper_body_action.params["full_after_steps"] = 0

        sensor = SceneEntityCfg(
            "contact_forces", body_names=G1_FOOT_BODY_NAMES, preserve_order=True
        )
        feet = SceneEntityCfg("robot", body_names=G1_FOOT_BODY_NAMES, preserve_order=True)
        paired = {"sensor_cfg": sensor, "asset_cfg": feet}
        timing = {"command_name": "base_velocity", "sensor_cfg": sensor}

        # Disable stair-only and legacy template terms.
        for name in (
            "tracking_lin_vel_x",
            "lin_vel_y",
            "forward_progress",
            "flat_yaw",
            "yaw_rate_penalty",
            "lateral_offset",
            "facing_travel",
            "descent_progress",
            "reached_platform",
            "feet_gait",
            "feet_swing_match",
            "feet_air_time_variance",
            "feet_stair_clearance",
            "feet_no_fly",
            "feet_lateral_distance",
            "feet_step_width",
            "feet_parallel",
            "feet_slip",
            "com_sway",
            "whole_body_dynamics",
            "feet_forward_impact",
            "feet_trailing",
            "feet_support_ahead",
        ):
            if hasattr(self.rewards, name):
                setattr(self.rewards, name, None)
        self.terminations.descent_stall = None

        # Omnidirectional velocity and heading tracking.
        course = dict(
            command_name="base_velocity",
            full_angle=math.radians(12),
            turn_angle=math.radians(45),
        )
        self.rewards.track_lin_vel_xy = RewardTermCfg(
            func=balanced.VelocityTracking,
            weight=8.0,
            params={**course, "std": 0.35},
        )
        self.rewards.target_lateral = RewardTermCfg(
            func=balanced.target_lateral_l2,
            weight=-2.0,
            params=course,
        )
        self.rewards.target_heading = RewardTermCfg(
            func=balanced.heading_error_l2,
            weight=-4.0,
            params=dict(command_name="base_velocity", cap=math.radians(35)),
        )
        self.rewards.heading_tracking.weight = 4.0

        # Base posture & COM stability (adapted to G1 height 0.751 m).
        self.rewards.flat_orientation = RewardTermCfg(
            func=balanced.orientation_band, weight=-4.0
        )
        self.rewards.torso_pitch = RewardTermCfg(
            func=balanced.torso_pitch_band,
            weight=-8.0,
            params=dict(
                asset_cfg=SceneEntityCfg("robot", body_names=["torso_link"]),
                backward=math.radians(2),
                forward=math.radians(8),
            ),
        )
        self.rewards.base_height = RewardTermCfg(
            func=balanced.SupportHeightBand,
            weight=-10.0,
            params={
                **paired,
                "target_height": G1_STANCE_HEIGHT,
                "tolerance": 0.035,
                "alpha": 0.2,
            },
        )
        self.rewards.base_linear_velocity.weight = -4.0
        self.rewards.base_angular_velocity.weight = -0.5

        # Action smoothness, energy, and real per-joint G1 hardware torque limits.
        self.rewards.action_rate.weight = -0.015
        self.rewards.action_rate2.weight = -0.02
        self.rewards.joint_power.weight = -1.0e-4
        self.rewards.joint_torques.weight = -1.0e-5
        self.rewards.dof_tor_limits = RewardTermCfg(
            func=balanced.joint_tor_limits_per_joint,
            weight=-10.0,
            params={"soft_ratio": 0.75},
        )

        # Upper-body posture: decouple waist, shoulders, arms, and wrists.
        self.rewards.waist_yaw_bias = RewardTermCfg(
            func=balanced.WaistYawBias,
            weight=-2.0,
            params=dict(
                asset_cfg=SceneEntityCfg("robot", joint_names=["waist_yaw_joint"]),
                command_name="base_velocity",
                time_constant=0.4,
            ),
        )
        arm = self.rewards.joint_arm_deviation
        arm.weight = -1.0
        arm.params = dict(
            asset_cfg=SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_pitch_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_elbow_joint",
                ],
            )
        )
        self.rewards.wrist_deviation = RewardTermCfg(
            func=arm.func,
            weight=-1.5,
            params=dict(
                asset_cfg=SceneEntityCfg("robot", joint_names=[".*_wrist_.*_joint"])
            ),
        )
        # G1 standing shoulder roll is ±0.16 rad (~9.2 deg), centered in [8, 12] deg.
        self.rewards.shoulder_outward = RewardTermCfg(
            func=balanced.shoulder_outward_band,
            weight=-4.0,
            params=dict(
                asset_cfg=SceneEntityCfg(
                    "robot",
                    preserve_order=True,
                    joint_names=["left_shoulder_roll_joint", "right_shoulder_roll_joint"],
                ),
                lower=math.radians(8),
                upper=math.radians(12),
            ),
        )

        # Foot timing & stability (windows tuned for calm, wide real-robot G1
        # strides ~0.30-0.45s air / 2.4-3.2 Hz total cadence; blocks both
        # two-footed flight hopping and <0.20s fast shuffling).
        self.rewards.feet_both_air = RewardTermCfg(
            func=balanced.feet_both_air,
            weight=-5.0,
            params={"sensor_cfg": sensor},
        )
        self.rewards.feet_air_time = RewardTermCfg(
            func=balanced.FootTimingWindow,
            weight=18.0,
            params={
                **timing,
                "mode": "air",
                "bounds": (0.20, 0.32, 0.50, 0.75),
                "peak": 1.0,
                "short_penalty": 0.60,
                "require_other_stance": True,
                "scale_by_duration": True,
                "log_min_time": 0.04,
            },
        )
        self.rewards.feet_contact_time = RewardTermCfg(
            func=balanced.FootTimingWindow,
            weight=6.0,
            params={
                **timing,
                "mode": "contact",
                "bounds": (0.20, 0.35, 0.70, 1.10),
                "peak": 0.5,
                "short_penalty": 0.30,
                "scale_by_duration": True,
                "log_min_time": 0.04,
            },
        )
        self.rewards.feet_single_stance = RewardTermCfg(
            func=balanced.single_support_relaxed,
            weight=2.5,
            params=timing,
        )
        self.rewards.feet_distance_y = RewardTermCfg(
            func=balanced.step_width_band,
            weight=-20.0,
            params={
                "asset_cfg": feet,
                "min_width": 0.14,
                "max_width": 0.38,
                "wide_scale": 0.25,
            },
        )
        self.rewards.feet_ground_parallel = RewardTermCfg(
            func=balanced.support_sole_tilt,
            weight=-2.0,
            params=paired,
        )
        self.rewards.feet_slide = RewardTermCfg(
            func=balanced.support_slip,
            weight=-0.8,
            params=paired,
        )
        self.rewards.feet_stumble.weight = -1.5
        self.rewards.feet_stumble.params["horizontal_ratio"] = 5.0

        # Fall & undesired contacts.
        self.rewards.pelvis_contact = RewardTermCfg(
            func=mdp.undesired_contacts,
            weight=-200.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_BASE_BODY_NAMES),
                "threshold": 1.0,
            },
        )
        self.rewards.fall_body_contacts = RewardTermCfg(
            func=mdp.undesired_contacts,
            weight=-12.0,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=G1_FALL_CONTACT_BODY_NAMES
                ),
                "threshold": 1.0,
            },
        )


@configclass
class RobotBalancedFlatMid360SEnvCfg(RobotBalancedFlatEnvCfg):
    """Stage 1: Balanced-Flat walking with live MID-360S visual reconstruction.

    Matches H2's two-stage pipeline: learn clean omnidirectional walking and
    swing/stance timing first with ``FootTimingWindow`` bonuses, then resume
    into ``Unitree-G1-Velocity-Universal-Arm-MID360S`` (Stage 2) to switch to
    ``StepCost`` + ``FootTerrainCost`` + ``ArmSwingCenter``.
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = True
        _enable_mid360_lidar_reconstruction(self, profile_name="mid360s")


@configclass
class RobotBalancedFlatMid360SPlayEnvCfg(RobotBalancedFlatMid360SEnvCfg):
    """Evaluation / playback config for Stage 1 Balanced-Flat MID-360S policy."""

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
