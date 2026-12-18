import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg


CTRLLAB_ROOT = Path(__file__).resolve().parents[7]
DEFAULT_G1_URDF_PATH = (
    CTRLLAB_ROOT / "assets/isaaclab/unitree_robots/g1/urdf/g1_29dof_torsobase_simplified.urdf"
)
G1_URDF_PATH = os.environ.get("CTRLLAB_G1_URDF_PATH", str(DEFAULT_G1_URDF_PATH))
G1_HEIGHT_SCANNER_PRIM_PATH = "{ENV_REGEX_NS}/Robot/pelvis"
G1_MID360_PRIM_PATH = os.environ.get("CTRLLAB_G1_MID360_PRIM_PATH", "{ENV_REGEX_NS}/Robot/pelvis")
G1_LIDAR_RECON_CHECKPOINT = os.environ.get(
    "CTRLLAB_G1_LIDAR_RECON_CHECKPOINT",
    str(CTRLLAB_ROOT / "assets/checkpoints/go2_lidar_reconstructor_phase1.pt"),
)
G1_MID360S_CHECKPOINT = os.environ.get(
    "CTRLLAB_G1_MID360S_CHECKPOINT",
    str(CTRLLAB_ROOT / "assets/checkpoints/g1_mid360s_finetuned.pt"),
)

# Keep the source task's action and observation ordering.
G1_LEG_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
]

G1_WAIST_JOINT_NAMES = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]

G1_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

G1_JOINT_NAMES = G1_LEG_JOINT_NAMES + G1_WAIST_JOINT_NAMES + G1_ARM_JOINT_NAMES
G1_NUM_ACTIONS = len(G1_JOINT_NAMES)

G1_FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
G1_BASE_BODY_NAMES = ["pelvis"]
G1_FALL_CONTACT_BODY_NAMES = ["pelvis", "torso_link", "head_link"]
G1_UNDESIRED_CONTACT_BODY_NAMES = G1_FALL_CONTACT_BODY_NAMES + [
    ".*_hip_(pitch|yaw)_link",
    ".*_knee_link",
    ".*_shoulder_(pitch|yaw)_link",
    ".*_elbow_link",
]
G1_SOLE_OFFSET = 0.039
# Standing pelvis height for the slightly more extended V3 stance below.
# The previous bent-knee stance used 0.784 m; URDF FK for the V3 pose gives
# 0.790 m including the same sole offset convention.
G1_SPAWN_HEIGHT = 0.790
G1_STANCE_HEIGHT = G1_SPAWN_HEIGHT - G1_SOLE_OFFSET

G1_STANDING_JOINT_POS = dict.fromkeys(G1_JOINT_NAMES, 0.0)
for side, roll in (("left", 0.16), ("right", -0.16)):
    G1_STANDING_JOINT_POS.update({
        f"{side}_hip_pitch_joint": -0.16,
        f"{side}_knee_joint": 0.32,
        f"{side}_ankle_pitch_joint": -0.16,
        f"{side}_shoulder_pitch_joint": 0.35,
        f"{side}_shoulder_roll_joint": roll,
        f"{side}_elbow_joint": 0.87,
    })

# Effort and velocity limits match the bundled URDF. Gains follow the G1
# delayed-PD baseline for the legs, waist and arms.
G1_ACTUATOR_GROUPS = {
    "hips": ((88.0, 32.0, 90.0, 2.0), ".*_hip_.*_joint"),
    "knees": ((139.0, 20.0, 140.0, 2.5), ".*_knee_joint"),
    "ankles": ((50.0, 37.0, 20.0, 1.0), ".*_ankle_.*_joint"),
    "waist_yaw": ((88.0, 32.0, 90.0, 2.5), "waist_yaw_joint"),
    "waist_pitch_roll": ((50.0, 37.0, 60.0, 2.5), "waist_(pitch|roll)_joint"),
    "arms": ((25.0, 37.0, 25.0, 1.0), ".*_(shoulder_.*|elbow|wrist_roll)_joint"),
    "wrists": ((5.0, 22.0, 5.0, 0.5), ".*_wrist_(pitch|yaw)_joint"),
}

UNITREE_G1_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=G1_URDF_PATH,
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=True,
        activate_contact_sensors=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, G1_SPAWN_HEIGHT),
        joint_pos=G1_STANDING_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        name: DelayedPDActuatorCfg(
            joint_names_expr=[joint_pattern],
            effort_limit=effort,
            effort_limit_sim=effort,
            velocity_limit=velocity,
            velocity_limit_sim=velocity,
            stiffness=stiffness,
            damping=damping,
            armature=0.03,
            min_delay=0,
            max_delay=1,
        )
        for name, ((effort, velocity, stiffness, damping), joint_pattern) in G1_ACTUATOR_GROUPS.items()
    },
)
