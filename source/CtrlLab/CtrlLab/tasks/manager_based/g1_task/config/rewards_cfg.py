import math

import isaaclab.envs.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from .. import mdp as g1_mdp
from ..assets import (
    G1_ARM_JOINT_NAMES as H2_ARM_JOINT_NAMES,
    G1_BASE_BODY_NAMES as H2_BASE_BODY_NAMES,
    G1_FALL_CONTACT_BODY_NAMES as H2_FALL_CONTACT_BODY_NAMES,
    G1_FOOT_BODY_NAMES as H2_FOOT_BODY_NAMES,
    G1_UNDESIRED_CONTACT_BODY_NAMES as H2_UNDESIRED_CONTACT_BODY_NAMES,
    G1_WAIST_JOINT_NAMES as H2_WAIST_JOINT_NAMES,
    G1_STANCE_HEIGHT,
)


@configclass
class RewardsCfg:
    """Reward terms for the G1 locomotion MDP."""

    # -- task
    # Keep the three locomotion objectives separate. The former XY term
    # rewarded lateral velocity and the former world-X term conflicted with
    # base-frame commands after the robot yawed.
    track_lin_vel_xy = None
    track_ang_vel_z = None
    track_forward_progress = None
    tracking_lin_vel_x = RewTerm(
        func=g1_mdp.tracking_lin_vel_x,
        weight=8.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            "command_threshold": 0.05,
            "command_relative": False,
            "min_command_speed": 0.15,
        },
    )
    forward_progress = RewTerm(
        func=g1_mdp.forward_progress,
        weight=0.0,
        params={"command_name": "base_velocity", "command_threshold": 0.05},
    )
    lin_vel_y = RewTerm(
        func=g1_mdp.lin_vel_y_l2,
        weight=-0.8,
        params={"command_name": "base_velocity", "command_threshold": 0.05},
    )
    # Stairs keep both of these at -6 / -3. A flight with open sides needs the
    # absolute yaw and the distance from the lane centre, because a yawed robot
    # that walks along its own heading is invisible to ``lin_vel_y_l2``.
    lateral_offset = RewTerm(
        func=g1_mdp.lateral_offset_l2,
        weight=0.0,
        params={"command_name": "base_velocity", "deadband": 0.15, "command_threshold": 0.05},
    )
    flat_yaw = RewTerm(func=g1_mdp.flat_yaw_l2, weight=0.0)
    # Stairs turn this on. No cost through 90 degrees from the travel
    # direction. Past that it rises, and facing backwards costs the most.
    facing_travel = None
    feet_forward_impact = None
    heading_tracking = RewTerm(
        func=g1_mdp.heading_tracking,
        weight=2.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25), "command_threshold": 0.05},
    )
    # Stairs turn this on for the step that finishes the flight.
    reached_platform = None
    # Stairs turn this on for a tile that spawns on a high landing.
    descent_progress = None

    # -- base (whole-body COM velocity / acceleration, not pelvis)
    base_linear_velocity = RewTerm(func=g1_mdp.com_lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=g1_mdp.com_ang_vel_xy_l2, weight=-2.0)
    base_lateral_velocity = None
    base_lateral_acc = RewTerm(
        func=g1_mdp.base_lateral_acc_l2,
        weight=-1e-3,
    )
    base_acc = RewTerm(
        func=g1_mdp.base_acc_l2,
        weight=-2.5e-4,
    )
    base_height = RewTerm(func=g1_mdp.base_height_l1, weight=-5.0, params={"target_height": 0.946})
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-7.0)
    # Stairs only. Whole-body COM oscillation; pelvis-only terms miss arm/torso sway.
    com_sway = None

    # -- joint and action regularization
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-8e-4)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2e-7)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1e-5)
    joint_power = RewTerm(func=g1_mdp.joint_power_norm, weight=-1e-4)
    joint_power_var = RewTerm(func=g1_mdp.joint_power_var, weight=-5e-5)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.015)
    action_rate2 = RewTerm(func=g1_mdp.action_smooth_l2, weight=-0.02)

    # -- posture
    joint_leg_deviation = RewTerm(
        func=g1_mdp.joint_deviation_l2,
        weight=-0.5,
        # Knee stays free so the swing can leave the standing pose. PIM penalizes the hip joints.
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_.*_joint")},
    )
    joint_waist_deviation = RewTerm(
        func=g1_mdp.joint_deviation_l2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=H2_WAIST_JOINT_NAMES)},
    )
    # Enabled on stairs/flat when waist is unlocked. Default off for rough.
    joint_waist_vel = None
    joint_arm_deviation = RewTerm(
        func=g1_mdp.joint_deviation_l2,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=H2_ARM_JOINT_NAMES)},
    )
    # -- joint limits
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    dof_vel_limits = RewTerm(func=mdp.joint_vel_limits, weight=-10.0, params={"soft_ratio": 0.75})
    dof_tor_limits = RewTerm(func=g1_mdp.joint_tor_limits, weight=-10.0, params={"soft_ratio": 0.75, "effort_limit": 360.0})

    # -- feet
    feet_air_time = RewTerm(
        func=g1_mdp.feet_air_time,
        weight=0.45,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "command_name": "base_velocity",
            "threshold": 0.45,
        },
    )
    feet_no_fly = RewTerm(
        func=g1_mdp.feet_no_fly,
        weight=0.25,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "command_threshold": 0.1,
        },
    )
    feet_lateral_distance = RewTerm(
        func=g1_mdp.feet_lateral_distance,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "min_distance": 0.18,
        },
    )
    # Enabled on the flat task. Rough and stairs leave these as None.
    feet_step_width = None
    feet_trailing = None
    feet_support_ahead = None
    joint_hip_pitch_deviation = None
    feet_ground_parallel = RewTerm(
        func=g1_mdp.feet_ground_parallel,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True)},
    )
    feet_parallel = RewTerm(
        func=g1_mdp.feet_parallel,
        weight=-2.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True)},
    )
    feet_slip = RewTerm(
        func=g1_mdp.feet_slip,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
        },
    )
    feet_contact_force = RewTerm(
        func=g1_mdp.feet_contact_force_excess,
        weight=-2.5e-4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "body_weight_scale": 1.0,
        },
    )
    contact_momentum = RewTerm(
        func=g1_mdp.contact_momentum,
        weight=-2.5e-4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
        },
    )
    feet_single_stance = RewTerm(
        func=g1_mdp.feet_air_time_positive_biped,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "command_threshold": 0.1,
        },
    )
    feet_distance_y = RewTerm(
        func=g1_mdp.feet_distance_y,
        weight=-50.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "min_distance": 0.18,
        },
    )
    feet_gait = RewTerm(
        func=g1_mdp.feet_gait,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "period": 0.8,
            "offset": (0.0, 0.5),
            "stance_ratio": 0.6,
            "command_threshold": 0.1,
        },
    )
    feet_contact_time = RewTerm(
        func=g1_mdp.feet_contact_time,
        weight=0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "command_name": "base_velocity",
            "threshold": 0.45,
        },
    )
    feet_air_time_variance = RewTerm(
        func=g1_mdp.air_time_variance_penalty,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
        },
    )
    feet_air_vel = RewTerm(
        func=g1_mdp.feet_air_vel_norm,
        weight=-0.04,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
        },
    )
    feet_slide = RewTerm(
        func=g1_mdp.feet_slide,
        weight=-0.8,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
        },
    )
    feet_vel = RewTerm(
        func=g1_mdp.feet_vel_norm,
        weight=-2e-3,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True)},
    )
    feet_acc = RewTerm(
        func=g1_mdp.feet_acc_norm,
        weight=-8e-4,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=H2_FOOT_BODY_NAMES, preserve_order=True)},
    )
    feet_stumble = RewTerm(
        func=g1_mdp.feet_stumble_norm,
        weight=-1.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True)},
    )
    feet_clearance = RewTerm(
        func=g1_mdp.feet_clearance_l2,
        weight=-4.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "target_feet_height": -0.70,
        },
    )
    feet_swing_height = RewTerm(
        func=g1_mdp.feet_swing_height,
        weight=0.75,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "target_feet_height": -0.67,
            "height_std": 0.10,
        },
    )
    feet_stair_clearance = RewTerm(
        func=g1_mdp.feet_stair_clearance,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "foot_sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True),
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
            "clearance": 0.03,
            "descend_clearance": 0.02,
            "min_rise": 0.01,
            "rise_for_full_weight": 0.08,
            "height_std": 0.06,
            "front_x_min": 0.05,
            "front_x_max": 1.05,
            # Stairs override to False: keep air window, drop tread height target.
            "use_height_target": True,
            "air_full_min": 0.20,
            "air_full_max": 1.0,
            "air_zero_min": 0.05,
            "air_zero_max": 1.20,
        },
    )
    # DISABLED (marked): sole/edge/support cluster off for current stairs.
    # Implementations remain in mdp/rewards.py for reactivation.
    feet_sole_on_tread = None
    # Was RewTerm(func=g1_mdp.feet_edge_penalty, weight=-4.0, params={
    #     terrain height_scanner, edge_height_threshold=0.035, edge_radius=0.05,
    #     foot_x_range=(-0.025, 0.12), foot_y_range=(-0.03, 0.03), ...}).
    feet_edge_penalty = None
    support_force_z_axis = RewTerm(
        func=g1_mdp.support_force_z_axis_norm,
        weight=-1e-4,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FOOT_BODY_NAMES, preserve_order=True)},
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_UNDESIRED_CONTACT_BODY_NAMES),
        },
    )
    fall_body_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-12.0,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_FALL_CONTACT_BODY_NAMES),
        },
    )
    # Same scale as the G1 flat task: -200 before the manager multiplies by dt,
    # about -4 on the step the pelvis touches the ground.
    pelvis_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-200.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=H2_BASE_BODY_NAMES),
        },
    )
    stand_still = RewTerm(
        func=g1_mdp.stand_still_joint_deviation_l1,
        weight=-2.0,
        params={"command_name": "base_velocity", "command_threshold": 0.01},
    )

    # G1 flat-curriculum terms outside the reference reward set are disabled.
    feet_mirror_diff = None
    feet_air_time_balance = None
    feet_alternating = None
    feet_high_frequency_penalty = None
    feet_overdue_penalty = None
    feet_short_step_penalty = None
    feet_step_frequency_tracking = None
    feet_step_length_balance = None
    feet_step_length_tracking = None
    feet_swing_forward_tracking = None
    feet_swing_time = None
    joint_mirror = None
    stance_leg_extension = None
    yaw_rate_penalty = None
    floating_base = None
    wbc_cmd_ddq = None
    # Enabled on stairs. Foot forces vs COM linear momentum (inverted pendulum).
    whole_body_dynamics = None
