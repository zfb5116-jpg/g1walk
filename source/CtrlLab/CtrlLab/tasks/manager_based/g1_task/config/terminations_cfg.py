import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from .. import mdp as g1_mdp
from ..assets import (
    G1_BASE_BODY_NAMES,
    G1_FALL_CONTACT_BODY_NAMES,
    G1_UNDESIRED_CONTACT_BODY_NAMES,
)


@configclass
class TerminationsCfg:
    """Termination terms for the G1 MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Stairs turn this on. Reaching the top landing ends the episode as a timeout.
    reached_platform = None
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.75})
    # Stairs turn this on: a high-landing tile has to make progress.
    descent_stall = None

    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_BASE_BODY_NAMES),
            "threshold": 1.0,
        },
    )

    fall_body_contact = DoneTerm(
        func=g1_mdp.illegal_contact_out_of_time,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FALL_CONTACT_BODY_NAMES),
            # End a fall quickly while leaving brief non-fall contact transients to the reward.
            "threshold": 0.08,
        },
    )

    contact_out_of_time = DoneTerm(
        func=g1_mdp.illegal_contact_out_of_time,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_UNDESIRED_CONTACT_BODY_NAMES),
            "threshold": 0.25,
            # Two thigh links brushing past each other reads 2-10 N for longer
            # than 0.25 s on flat ground with the pelvis upright. A knee or hip
            # actually resting on a riser is tens to hundreds of newtons, so
            # 30 N separates the two without loosening a real collision.
            "min_force": 30.0,
        },
    )
