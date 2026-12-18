import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
import isaaclab.envs.mdp as mdp
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from ..assets import G1_LEG_JOINT_NAMES, G1_SOLE_OFFSET, G1_SPAWN_HEIGHT
from ..robot_env import RobotEnv
from .com import (
    com_ang_vel_b,
    com_lin_vel_b,
    com_lin_vel_w,
    com_spatial_acc_b,
    link_masses,
    mass_weighted_com,
    total_mass,
)

"""
Velocity-tracking rewards.
"""


def track_lin_vel_xy_exp(
        env: ManagerBasedRLEnv,
        std: float,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    # compute the error
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - com_lin_vel_b(asset)[:, :2]),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std ** 2) * contacts.any(dim=-1)


def track_ang_vel_z_exp(
        env: ManagerBasedRLEnv,
        std: float,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    # compute the error
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - com_ang_vel_b(asset)[:, 2])
    return torch.exp(-ang_vel_error / std ** 2) * contacts.any(dim=-1)


def tracking_lin_vel_x(
        env: ManagerBasedRLEnv,
        command_name: str,
        std: float = 0.5,
        command_threshold: float = 0.15,
        command_relative: bool = False,
        min_command_speed: float = 0.15,
        relative_weight: float = 0.5,
        world_frame: bool = False,
) -> torch.Tensor:
    """Track the commanded forward speed.

    The default compares the base-frame forward speed, so the reward follows
    the face. ``world_frame`` compares the world +x speed instead, which is
    the stair direction. The face can then yaw without the reward walking
    the robot off the flight.
    """
    if not 0.0 < std < float("inf"):
        raise ValueError("std must be finite and positive.")
    if not 0.0 <= command_threshold < float("inf"):
        raise ValueError("command_threshold must be finite and non-negative.")
    if not 0.0 < min_command_speed < float("inf"):
        raise ValueError("min_command_speed must be finite and positive.")
    if not 0.0 <= relative_weight <= 1.0:
        raise ValueError("relative_weight must be finite and in [0, 1].")
    asset: Articulation = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold
    forward_speed = com_lin_vel_w(asset)[:, 0] if world_frame else com_lin_vel_b(asset)[:, 0]
    error = forward_speed - command[:, 0]
    absolute_score = torch.exp(-torch.square(error / std))
    if not command_relative or relative_weight == 0.0:
        score = absolute_score
    else:
        bandwidth = std * command[:, 0].abs().clamp_min(min_command_speed)
        relative_score = torch.exp(-torch.square(error / bandwidth))
        score = (1.0 - relative_weight) * absolute_score + relative_weight * relative_score
    return score * moving


def forward_progress(
        env: ManagerBasedRLEnv,
        command_name: str,
        command_threshold: float = 0.05,
) -> torch.Tensor:
    """Reward forward motion toward positive forward commands, capped at target speed."""
    asset: Articulation = env.scene["robot"]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    target = command_x.clamp_min(0.0)
    forward_speed = com_lin_vel_b(asset)[:, 0].clamp_min(0.0)
    score = torch.minimum(forward_speed, target) / target.clamp_min(command_threshold)
    return score * (command_x > command_threshold)


def heading_tracking(
        env: ManagerBasedRLEnv,
        command_name: str,
        std: float = 0.5,
        command_threshold: float = 0.05,
        use_target_heading: bool = False,
) -> torch.Tensor:
    """Track the heading controller's yaw-rate command in the base frame.

    A zero yaw command therefore rewards zero yaw rate, which prevents the
    policy from turning while it is trying to climb straight ahead.
    """
    if not 0.0 < std < float("inf"):
        raise ValueError("std must be finite and positive.")
    if not 0.0 <= command_threshold < float("inf"):
        raise ValueError("command_threshold must be finite and non-negative.")
    asset: Articulation = env.scene["robot"]
    if use_target_heading:
        term = env.command_manager.get_term(command_name)
        target = getattr(term, "heading_target", torch.zeros_like(asset.data.heading_w))
        error = torch.remainder(target - asset.data.heading_w + torch.pi, 2.0 * torch.pi) - torch.pi
    else:
        command = env.command_manager.get_command(command_name)
        error = com_ang_vel_b(asset)[:, 2] - command[:, 2]
    return torch.exp(-torch.square(error / std))


def yaw_rate_penalty(
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared yaw-rate error against the commanded angular velocity."""
    asset = env.scene[asset_cfg.name]
    yaw_rate = com_ang_vel_b(asset)[:, 2]
    command = env.command_manager.get_command(command_name)[:, 2]
    return torch.square(yaw_rate - command)


def flat_yaw_l2(
        env: ManagerBasedRLEnv,
        deadband: float = 0.0,
        max_value: float | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        command_name: str | None = None,
        target_heading: float = 0.0,
) -> torch.Tensor:
    """Squared world yaw beyond a deadband, in rad^2.

    ``heading_tracking`` only matches the yaw *rate* command. A policy that
    turns once and then holds the new heading pays nothing there, and on a
    flight with open sides that held heading error is what walks the robot
    off the tread. This term measures the absolute angle, so it only suits
    tasks whose command is a fixed direction.

    ``deadband`` leaves a heading error that still fits on a narrow flight
    unpenalized. ``max_value`` caps the term so a robot that is already 180
    degrees around cannot produce a penalty that dwarfs the task reward and
    destabilizes the value function.
    """
    if deadband < 0.0:
        raise ValueError("deadband must be non-negative.")
    asset: Articulation = env.scene[asset_cfg.name]
    yaw = asset.data.heading_w
    if command_name is None:
        target = torch.full_like(yaw, float(target_heading))
    else:
        target = env.command_manager.get_term(command_name).heading_target
    error = torch.remainder(yaw - target + torch.pi, 2.0 * torch.pi) - torch.pi
    excess = torch.clamp(torch.abs(error) - deadband, min=0.0)
    value = torch.square(excess)
    if max_value is not None:
        value = torch.clamp(value, max=max_value)
    return value


def flat_yaw_l1(
        env: ManagerBasedRLEnv,
        deadband: float = 0.0,
        max_value: float | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        command_name: str | None = None,
        target_heading: float = 0.0,
) -> torch.Tensor:
    """World yaw beyond a deadband, in radians.

    The slope stays constant until ``max_value``. Squaring and then clamping
    made the gradient vanish once the heading error was about 16 degrees, so
    a stair correction that crossed the cap was never pulled back.
    """
    if deadband < 0.0:
        raise ValueError("deadband must be non-negative.")
    if max_value is not None and max_value <= 0.0:
        raise ValueError("max_value must be positive.")
    asset: Articulation = env.scene[asset_cfg.name]
    yaw = asset.data.heading_w
    if command_name is None:
        target = torch.full_like(yaw, float(target_heading))
    else:
        target = env.command_manager.get_term(command_name).heading_target
    error = torch.remainder(yaw - target + torch.pi, 2.0 * torch.pi) - torch.pi
    excess = torch.clamp(torch.abs(error) - deadband, min=0.0)
    if max_value is not None:
        excess = torch.clamp(excess, max=max_value)
    return excess


def facing_travel_direction(
        env: ManagerBasedRLEnv,
        min_speed: float = 0.15,
        start_angle: float = 1.5708,
        limit_angle: float = 3.1416,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """How far the face has swung away from the direction it is travelling.

    The angle is between the root forward axis and the horizontal velocity.
    The head is fixed on the torso, so that axis is the head facing. The value
    stays zero through 90 degrees, including a sideways step, and reaches one
    when the face points opposite the travel. A slow step has no direction
    and scores zero.
    """
    if min_speed < 0.0 or not 0.0 <= start_angle < limit_angle:
        raise ValueError("min_speed must be non-negative and the angles must be ordered.")
    asset: Articulation = env.scene[asset_cfg.name]
    forward_b = torch.zeros_like(asset.data.root_pos_w)
    forward_b[:, 0] = 1.0
    facing = quat_apply(yaw_quat(asset.data.root_quat_w), forward_b)
    velocity = com_lin_vel_w(asset)[:, :2]
    speed = torch.linalg.vector_norm(velocity, dim=1)
    facing_xy = facing[:, :2]
    cos = (facing_xy * velocity).sum(dim=1) / (
        torch.linalg.vector_norm(facing_xy, dim=1).clamp(min=1.0e-6) * speed.clamp(min=1.0e-6)
    )
    angle = torch.acos(cos.clamp(-1.0, 1.0))
    span = limit_angle - start_angle
    score = ((angle - start_angle) / span).clamp(0.0, 1.0)
    return torch.where(speed > min_speed, score, torch.zeros_like(score))


def lateral_offset_l2(
        env: ManagerBasedRLEnv,
        command_name: str,
        deadband: float = 0.15,
        max_value: float | None = None,
        command_threshold: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        target_frame: bool = False,
) -> torch.Tensor:
    """Squared sideways distance from the spawn lane, beyond a deadband.

    ``lin_vel_y_l2`` reads the base-frame lateral velocity, so a robot that
    yawed 60 degrees and then walks forward along its own heading pays almost
    nothing while it leaves a 2.4 m wide flight. This term measures the
    world-frame lateral distance from ``env_origins``, which is the lane
    centre for both the pyramid tiles and the straight flights.

    ``max_value`` caps the term for the same reason as ``flat_yaw_l2``: a
    robot that spawns off the lane must not collect a penalty so large that
    the value function diverges before the policy can learn to stay on it.
    """
    if deadband < 0.0:
        raise ValueError("deadband must be non-negative.")
    if not 0.0 <= command_threshold < float("inf"):
        raise ValueError("command_threshold must be finite and non-negative.")
    asset: Articulation = env.scene[asset_cfg.name]
    world_delta = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    if target_frame:
        target_heading = env.command_manager.get_term(command_name).heading_target
        offset = -torch.sin(target_heading) * world_delta[:, 0] + torch.cos(target_heading) * world_delta[:, 1]
    else:
        offset = world_delta[:, 1]
    excess = torch.clamp(torch.abs(offset) - deadband, min=0.0)
    value = torch.square(excess)
    if max_value is not None:
        value = torch.clamp(value, max=max_value)
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold
    return value * moving


def lateral_offset_l1(
        env: ManagerBasedRLEnv,
        command_name: str,
        deadband: float = 0.15,
        max_value: float | None = None,
        command_threshold: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sideways distance from the spawn lane beyond a deadband, in metres.

    ``max_value`` caps the distance, not its square, so the pull toward the
    lane centre does not disappear before the robot reaches the edge of a
    2.4 m flight.
    """
    if deadband < 0.0:
        raise ValueError("deadband must be non-negative.")
    if max_value is not None and max_value <= 0.0:
        raise ValueError("max_value must be positive.")
    if not 0.0 <= command_threshold < float("inf"):
        raise ValueError("command_threshold must be finite and non-negative.")
    asset: Articulation = env.scene[asset_cfg.name]
    offset = asset.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    excess = torch.clamp(torch.abs(offset) - deadband, min=0.0)
    if max_value is not None:
        excess = torch.clamp(excess, max=max_value)
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold
    return excess * moving


def lin_vel_y_l2(
        env: ManagerBasedRLEnv,
        command_name: str,
        command_threshold: float = 0.05,
        world_frame: bool = False,
        deadband: float = 0.0,
        linear: bool = False,
        max_value: float | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize lateral velocity during commanded locomotion.

    The default is the base-frame side speed, so a yawed robot walking along
    the stairs is penalized. ``world_frame`` uses the world y speed, which is
    drift off the stair lane. With ``linear`` the term is the excess speed in
    m/s instead of its square, so the pull does not fade near the centre and
    a diagonal walk costs the same as a pure sidestep. ``max_value`` caps it.
    """
    if not 0.0 <= command_threshold < float("inf"):
        raise ValueError("command_threshold must be finite and non-negative.")
    if deadband < 0.0:
        raise ValueError("deadband must be non-negative.")
    if max_value is not None and max_value <= 0.0:
        raise ValueError("max_value must be positive.")
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold
    lateral = com_lin_vel_w(asset)[:, 1] if world_frame else com_lin_vel_b(asset)[:, 1]
    speed = torch.abs(lateral)
    if linear:
        excess = torch.clamp(speed - deadband, min=0.0)
        if max_value is not None:
            excess = torch.clamp(excess, max=max_value)
        return excess * moving
    beyond = torch.clamp(speed - deadband, min=0.0)
    value = torch.square(beyond)
    if max_value is not None:
        value = torch.clamp(value, max=max_value)
    return value * moving


def feet_forward_impact(
        env: RobotEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        threshold_scale: float = 0.2,
) -> torch.Tensor:
    """Backward foot force above normal shear, in newtons.

    Same idea as the quadruped plate penalty: a vertical face produces a
    horizontal spike, and force below the threshold is left alone. Here only
    the backward component in the yaw frame counts, which is the riser pushing
    the foot back. Push-off, which pushes the foot forward, is not included.
    """
    if threshold_scale < 0.0:
        raise ValueError("threshold_scale must be non-negative.")
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_w = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    n, history, n_feet, _ = forces_w.shape
    yaw = yaw_quat(asset.data.root_quat_w).view(n, 1, 1, 4).expand(-1, history, n_feet, -1).reshape(-1, 4)
    forward = quat_apply_inverse(yaw, forces_w.reshape(-1, 3)).view(n, history, n_feet, 3)[..., 0]
    backward = (-forward).amax(dim=1)
    threshold = env.masses.to(device=backward.device, dtype=backward.dtype) * 9.81 * float(threshold_scale)
    excess = torch.clamp(backward - threshold.unsqueeze(1), min=0.0)
    return torch.sum(excess, dim=1)


# Compatibility aliases for older configs and checkpoints.
track_forward_velocity = tracking_lin_vel_x
track_forward_world_velocity = tracking_lin_vel_x


"""
base penalty
"""


def base_acc_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize whole-body COM vertical linear and roll/pitch angular acceleration."""
    asset: Articulation = env.scene[asset_cfg.name]
    acc_b = com_spatial_acc_b(asset)
    return torch.square(acc_b[:, 2]) + 0.02 * torch.sum(torch.square(acc_b[:, 3:5]), dim=1)


def base_lateral_velocity_l2(
        env: ManagerBasedRLEnv,
        command_name: str,
        command_threshold: float = 0.15,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize sideways COM velocity while walking primarily forward.

    Sideways commands are exempted so this term suppresses unwanted sway without
    making a commanded lateral walk impossible.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    forward_mode = torch.abs(command[:, 1]) < command_threshold
    return torch.square(com_lin_vel_b(asset)[:, 1]) * forward_mode


def base_lateral_acc_l2(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize rapid left-right COM acceleration that causes visible sway."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(com_spatial_acc_b(asset)[:, 1])


def com_lin_vel_z_l2(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize whole-body COM vertical velocity (body frame)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(com_lin_vel_b(asset)[:, 2])


def com_ang_vel_xy_l2(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize equivalent COM roll/pitch rate (body frame)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(com_ang_vel_b(asset)[:, :2]), dim=1)


def com_sway_l2(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        lateral_weight: float = 1.0,
        foreaft_weight: float = 1.0,
        vertical_weight: float = 1.0,
        ema_alpha: float = 0.1,
        max_value: float | None = 0.25,
) -> torch.Tensor:
    """Penalize oscillatory whole-body COM motion, not steady climbing.

    Uses the mass-weighted link COM velocity in a yaw-only frame. Each axis
    is high-pass filtered with an EMA: ``(v - ema)^2`` is large when the COM
    rocks, and near zero when it holds a steady climbing velocity (including
    the vertical rise on stairs). ``ema_alpha`` is the blend toward the
    latest sample; at 50 Hz, 0.1 is about a 0.2 s time constant. ``max_value``
    caps a fall.
    """
    if lateral_weight < 0.0 or foreaft_weight < 0.0 or vertical_weight < 0.0:
        raise ValueError("component weights must be non-negative.")
    if not 0.0 < ema_alpha <= 1.0:
        raise ValueError("ema_alpha must be in (0, 1].")
    asset: Articulation = env.scene[asset_cfg.name]
    com_vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), com_lin_vel_w(asset))

    if not hasattr(env, "_com_sway_ema") or env._com_sway_ema.shape[0] != env.num_envs:
        env._com_sway_ema = com_vel_yaw.detach().clone()
    # First step after reset: seed the EMA so a spawn does not look like a rock.
    fresh = env.episode_length_buf <= 1
    env._com_sway_ema = torch.where(fresh.unsqueeze(-1), com_vel_yaw, env._com_sway_ema)
    alpha = float(ema_alpha)
    ema = (1.0 - alpha) * env._com_sway_ema + alpha * com_vel_yaw
    osc = com_vel_yaw - ema
    env._com_sway_ema = ema.detach()

    weights = torch.tensor(
        [foreaft_weight, lateral_weight, vertical_weight],
        device=com_vel_yaw.device,
        dtype=com_vel_yaw.dtype,
    )
    value = torch.sum(weights * torch.square(osc), dim=-1)
    # Fresh steps contribute nothing; the seeded EMA would otherwise zero out
    # but keep the path explicit.
    value = torch.where(fresh, torch.zeros_like(value), value)
    if max_value is not None:
        value = torch.clamp(value, max=float(max_value))
    return value


def _supporting_foot_z(env: RobotEnv) -> torch.Tensor:
    """Body-frame z of the foot that sets the pelvis-height reference.

    A foot still on the ground wins. Among those, the higher one, so a foot
    probing a lower step does not make the pelvis look suddenly tall. With
    both feet in the air, the higher foot is used. Body-frame z is larger
    (less negative) for the higher foot.
    """
    env.update_feet_state()
    z_vals = env.feet_pos_b[:, :, 2]
    sensor: ContactSensor | None = env.scene.sensors.get("contact_forces")
    if sensor is None:
        return z_vals.max(dim=1).values
    asset: Articulation = env.asset
    feet_names = [asset.body_names[int(i)] for i in env.feet_id_b]
    name_to_sensor = {name: i for i, name in enumerate(sensor.body_names)}
    if any(name not in name_to_sensor for name in feet_names):
        return z_vals.max(dim=1).values
    sensor_ids = [name_to_sensor[name] for name in feet_names]
    contact = sensor.data.net_forces_w[:, sensor_ids, :].norm(dim=-1) > 1.0
    supported = torch.where(contact, z_vals, torch.full_like(z_vals, float("-inf")))
    higher_supported = supported.max(dim=1).values
    higher_any = z_vals.max(dim=1).values
    return torch.where(contact.any(dim=1), higher_supported, higher_any)


def _higher_foot_world_z(env: RobotEnv) -> torch.Tensor:
    """World z of the foot used by :func:`_supporting_foot_z`."""
    asset: Articulation = env.asset
    z_vals = asset.data.body_pos_w[:, env.feet_id_b, 2]
    sensor: ContactSensor | None = env.scene.sensors.get("contact_forces")
    if sensor is None:
        return z_vals.max(dim=1).values
    feet_names = [asset.body_names[int(i)] for i in env.feet_id_b]
    name_to_sensor = {name: i for i, name in enumerate(sensor.body_names)}
    if any(name not in name_to_sensor for name in feet_names):
        return z_vals.max(dim=1).values
    sensor_ids = [name_to_sensor[name] for name in feet_names]
    contact = sensor.data.net_forces_w[:, sensor_ids, :].norm(dim=-1) > 1.0
    supported = torch.where(contact, z_vals, torch.full_like(z_vals, float("-inf")))
    higher_supported = supported.max(dim=1).values
    higher_any = z_vals.max(dim=1).values
    return torch.where(contact.any(dim=1), higher_supported, higher_any)


def _nearest_forward_drop_z(env: RobotEnv) -> torch.Tensor | None:
    """World z of the next tread, or NaN where none is close.

    The tread must sit at least 5 cm below the higher foot and within 0.45 m
    ahead, one step. A lower tread further along the scan does not count, so
    the pelvis is not asked to squat down a whole flight while still on the
    landing. Ahead means along the stair (+x), not along the face, so a turned
    torso still measures the step it is walking onto.
    """
    scanner = env.scene.sensors.get("height_scanner")
    hits_w = getattr(getattr(scanner, "data", None), "ray_hits_w", None)
    if hits_w is None or hits_w.ndim != 3 or hits_w.shape[1] == 0:
        return None
    asset: Articulation = env.asset
    root = asset.data.root_pos_w
    local = _relative_to_pelvis(
        hits_w, root, asset.data.root_quat_w, _scanner_world_aligned(scanner)
    )
    support_z = _higher_foot_world_z(env)
    ahead = (
        torch.isfinite(hits_w).all(dim=-1)
        & (local[:, :, 1].abs() < 0.25)
        & (local[:, :, 0] > 0.05)
        & (local[:, :, 0] < 0.45)
        & (hits_w[:, :, 2] < support_z.unsqueeze(1) - 0.05)
    )
    forward_x = torch.where(ahead, local[:, :, 0], torch.full_like(local[:, :, 0], float("inf")))
    nearest_x = forward_x.min(dim=1).values
    on_tread = ahead & ((local[:, :, 0] - nearest_x.unsqueeze(1)).abs() < 0.08)
    tread_z = torch.where(on_tread, hits_w[:, :, 2], torch.full_like(hits_w[:, :, 2], float("inf")))
    tread_z, _ = torch.sort(tread_z, dim=1)
    count = on_tread.sum(dim=1)
    mid = ((count - 1) // 2).clamp(min=0)
    drop_z = tread_z.gather(1, mid.unsqueeze(1)).squeeze(1)
    return torch.where(count > 0, drop_z, torch.full_like(drop_z, float("nan")))


def _pelvis_height(env: RobotEnv, use_forward_drop: bool) -> torch.Tensor:
    """Pelvis height above the stance reference, in metres.

    Normally the higher foot. With ``use_forward_drop``, a nearby lower tread
    replaces that foot and the measure is the world vertical gap, minus the
    sole-to-ankle offset. This keeps the stance reference on the lower step.
    """
    standing = -_supporting_foot_z(env)
    if not use_forward_drop:
        return standing
    drop_z = _nearest_forward_drop_z(env)
    if drop_z is None:
        return standing
    over_tread = env.asset.data.root_pos_w[:, 2] - drop_z - G1_SOLE_OFFSET
    return torch.where(torch.isfinite(drop_z), over_tread, standing)


def base_height_l2(
        env: RobotEnv,
        target_height: float,
        use_forward_drop: bool = False,
) -> torch.Tensor:
    base_height = _pelvis_height(env, use_forward_drop)
    return torch.square(base_height - target_height)


def base_height_l1(
        env: RobotEnv,
        target_height: float,
        use_forward_drop: bool = False,
) -> torch.Tensor:
    base_height = _pelvis_height(env, use_forward_drop)
    return torch.abs(base_height - target_height)


"""
joint
"""


def joint_deviation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(angle), dim=1)


def joint_power_norm(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    joint_tor = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(joint_vel) * torch.abs(joint_tor), dim=-1)


def joint_power_var(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    joint_tor = asset.data.applied_torque[:, asset_cfg.joint_ids]
    power = torch.abs(joint_vel * joint_tor)
    power_var = torch.var(power, dim=-1, unbiased=False)
    return power_var


def joint_tor_limits(env: ManagerBasedRLEnv,
                     soft_ratio: float,
                     asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
                     ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    effort_limits = asset.data.joint_effort_limits[:, joint_ids]
    out_of_limits = torch.abs(asset.data.applied_torque[:, joint_ids]) - effort_limits * soft_ratio
    # Cap the penalty contribution of each joint.
    out_of_limits = out_of_limits.clip_(min=0.0, max=1.0)
    return torch.sum(out_of_limits, dim=1)


"""
action
"""


def action_smooth_l2(env: RobotEnv) -> torch.Tensor:
    rate = env.action_manager.action + env.action_manager.prev_prev_action - 2 * env.action_manager.prev_action
    return torch.sum(torch.square(rate), dim=1)


"""
feet
"""


def feet_air_time_positive_biped(
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        command_threshold: float = 0.1,
        target_time: float = 0.4,
) -> torch.Tensor:
    """Reward a single-stance step near ``target_time``, penalize holding one foot up.

    Both-feet support and flight score zero. The score peaks when the stance
    and swing times are both near ``target_time`` and turns negative once either
    foot stays in that mode longer, so planting one leg and waving the other
    is not a stable optimum.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    shaped = target_time - torch.abs(in_mode_time - target_time)
    shaped = torch.clamp(shaped, min=-target_time)
    per_foot = torch.where(single_stance.unsqueeze(-1), shaped, torch.zeros_like(shaped))
    reward = torch.min(per_foot, dim=1).values
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return reward * moving


def feet_alternating(
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        command_threshold: float = 0.10,
) -> torch.Tensor:
    """Reward a single-foot touchdown on the side opposite the previous touchdown."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids] > 0.5
    single_touchdown = first_contact.sum(dim=1) == 1
    side = first_contact.float().argmax(dim=1)
    n_env = side.shape[0]
    last_side = getattr(env, "_g1_alternating_last_side", None)
    if last_side is None or last_side.shape[0] != n_env:
        last_side = torch.full((n_env,), -1, dtype=torch.long, device=side.device)
        env._g1_alternating_last_side = last_side
    reset = env.episode_length_buf <= 1
    last_side[reset] = -1
    valid = single_touchdown & (last_side >= 0)
    alternated = valid & (last_side != side)
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    reward = alternated.to(dtype=torch.float32) * moving
    update = single_touchdown
    last_side[update] = side[update]
    return reward


def feet_clearance_reward(
        env: RobotEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        target_height: float = -0.70,
        clearance_range: float = 0.08,
        command_threshold: float = 0.10,
) -> torch.Tensor:
    """Positive reward for lifting the swing foot above the flat-ground threshold."""
    if clearance_range <= 0.0:
        raise ValueError("clearance_range must be positive")
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    env.update_feet_state()
    swing = ~contact
    score = ((env.feet_pos_b[:, :, 2] - target_height) / clearance_range).clamp(0.0, 1.0)
    swing_count = swing.sum(dim=1)
    reward = (score * swing).sum(dim=1) / swing_count.clamp_min(1)
    moving = env.command_manager.get_command(command_name)[:, 0] > command_threshold
    return reward * (swing_count > 0).to(reward.dtype) * moving


def feet_clearance_flat_world(
        env: RobotEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        min_height: float = 0.025,
        full_height: float = 0.075,
        command_threshold: float = 0.10,
) -> torch.Tensor:
    """Reward swing-foot lift above the flat ground during single support.

    Height is measured at the sole relative to the local ground plane, so
    lowering the pelvis can no longer satisfy the clearance target. The score
    rises linearly from ``min_height`` to ``full_height`` and is active only
    when exactly one foot is carrying weight while a forward command is sent.
    """
    if min_height < 0.0:
        raise ValueError("min_height must be non-negative")
    if full_height <= min_height:
        raise ValueError("full_height must be greater than min_height")
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    asset: Articulation = env.scene["robot"]
    foot_pos_w = asset.data.body_pos_w[:, sensor_cfg.body_ids]
    sole_height = (
        foot_pos_w[..., 2]
        - G1_SOLE_OFFSET
        - env.scene.env_origins[:, 2].unsqueeze(-1)
    )
    score = (
        (sole_height - float(min_height)) / (float(full_height) - float(min_height))
    ).clamp(0.0, 1.0)
    single_stance = contact.sum(dim=1) == 1
    swing = ~contact
    forward_command = (
        env.command_manager.get_command(command_name)[:, 0] > command_threshold
    )
    reward = (score * swing.to(dtype=score.dtype)).sum(dim=1)
    return reward * (single_stance & forward_command).to(dtype=reward.dtype)


def feet_air_time_balance(
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Squared difference between the most recent left/right swing durations."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids].clamp(max=0.5)
    imbalance = torch.square(last_air[:, 0] - last_air[:, 1])
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.05
    return imbalance * moving


def feet_step_length_balance(
        env: RobotEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        command_threshold: float = 0.10,
) -> torch.Tensor:
    """Compare the latest left/right forward step lengths at touchdown."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    touch = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids] > 0.5
    asset: Articulation = env.scene["robot"]
    n_env = touch.shape[0]
    last_pos = getattr(env, "_g1_step_last_pos", None)
    last_len = getattr(env, "_g1_step_last_len", None)
    len_valid = getattr(env, "_g1_step_len_valid", None)
    if last_pos is None or last_pos.shape[0] != n_env:
        last_pos = asset.data.body_pos_w.new_zeros((n_env, 2, 2))
        last_len = asset.data.body_pos_w.new_zeros((n_env, 2))
        len_valid = torch.zeros((n_env, 2), dtype=torch.bool, device=touch.device)
        pos_valid = torch.zeros((n_env, 2), dtype=torch.bool, device=touch.device)
        env._g1_step_last_pos = last_pos
        env._g1_step_last_len = last_len
        env._g1_step_len_valid = len_valid
        env._g1_step_pos_valid = pos_valid
    else:
        pos_valid = env._g1_step_pos_valid
    reset = env.episode_length_buf <= 1
    len_valid[reset] = False
    pos_valid[reset] = False
    feet_xy = asset.data.body_pos_w[:, sensor_cfg.body_ids, :2]
    forward = torch.zeros_like(asset.data.root_pos_w)
    forward[:, 0] = 1.0
    forward_xy = quat_apply(yaw_quat(asset.data.root_quat_w), forward)[:, :2]
    for side in range(2):
        update = touch[:, side]
        if bool(update.any()):
            delta = feet_xy[update, side] - last_pos[update, side]
            last_len[update, side] = (delta * forward_xy[update]).sum(dim=-1).abs()
            len_valid[update, side] = pos_valid[update, side]
            last_pos[update, side] = feet_xy[update, side]
            pos_valid[update, side] = True
    imbalance = torch.abs(last_len[:, 0] - last_len[:, 1])
    valid = len_valid[:, 0] & len_valid[:, 1] & touch.any(dim=1)
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return imbalance * valid.to(imbalance.dtype) * moving


def joint_mirror_l2(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared mismatch between left and mirrored right leg joint angles."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset.find_joints(G1_LEG_JOINT_NAMES, preserve_order=True)[0]
    q = asset.data.joint_pos[:, ids]
    left = q[:, :6]
    right = q[:, 6:]
    signs = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0], device=q.device, dtype=q.dtype)
    return torch.sum(torch.square(left - right * signs), dim=1)


def feet_distance_y(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        min_distance: float = 0.18,
) -> torch.Tensor:
    """Penalize the feet being closer than ``min_distance`` in the base y axis.

    The returned value is positive when the feet are too close. Configure it
    with a negative weight. G1's nominal stance is wider than G1's 0.12 m, so
    the threshold is 0.18 m.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    feet_diff_b = quat_apply_inverse(asset.data.root_quat_w, feet_pos_w[:, 0] - feet_pos_w[:, 1])
    too_close = min_distance - torch.abs(feet_diff_b[:, 1])
    return torch.clamp(too_close, min=0.0)


# Front, rear, left, right, and center of the sole, in the foot link frame.
_FOOT_SOLE_OFFSETS = (
    (0.08, 0.0, 0.0),
    (-0.06, 0.0, 0.0),
    (0.0, 0.03, 0.0),
    (0.0, -0.03, 0.0),
    (0.0, 0.0, 0.0),
)


def _sole_points_w(pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Map the five sole samples to world coordinates. ``pos``/``quat`` are ``(N, F, *)``."""
    n, n_feet, _ = pos.shape
    offsets = pos.new_tensor(_FOOT_SOLE_OFFSETS)
    n_pts = offsets.shape[0]
    q = quat.reshape(-1, 4).unsqueeze(1).expand(-1, n_pts, -1).reshape(-1, 4)
    local = offsets.view(1, n_pts, 3).expand(n * n_feet, -1, -1).reshape(-1, 3)
    world = quat_apply(q, local).view(n, n_feet, n_pts, 3)
    return world + pos.unsqueeze(2)


def feet_no_fly(
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        command_threshold: float = 0.1,
        max_air_time: float = 0.5,
) -> torch.Tensor:
    """1 during a single-stance step, 0 if a foot stays up past ``max_air_time``."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    swing_air = torch.where(contact, torch.zeros_like(air_time), air_time)
    single = torch.sum(contact.int(), dim=1) == 1
    held_up = swing_air.max(dim=1).values > max_air_time
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return (single & ~held_up).to(dtype=torch.float32) * moving


def feet_lateral_distance(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        min_distance: float = 0.18,
) -> torch.Tensor:
    """How far the feet are inside ``min_distance``. Wider than that scores zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    feet_diff_b = quat_apply_inverse(asset.data.root_quat_w, feet_pos_w[:, 0] - feet_pos_w[:, 1])
    too_close = min_distance - torch.abs(feet_diff_b[:, 1])
    return torch.clamp(too_close, min=0.0)


def feet_step_width(
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        max_distance: float = 0.32,
) -> torch.Tensor:
    """How far the feet are outside ``max_distance``. Narrower stances score zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    feet_diff_b = quat_apply_inverse(asset.data.root_quat_w, feet_pos_w[:, 0] - feet_pos_w[:, 1])
    too_wide = torch.abs(feet_diff_b[:, 1]) - max_distance
    return torch.clamp(too_wide, min=0.0)


def feet_trailing(
        env: RobotEnv,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        max_rear_x: float = -0.15,
        command_threshold: float = 0.1,
) -> torch.Tensor:
    """How far a swing foot sits behind ``max_rear_x`` in the base frame.

    A planted foot is ignored, so the stance leg can stay behind the pelvis.
    The value is the sum over swing feet of how many metres they exceed the limit.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    env.update_feet_state()
    behind = torch.clamp(max_rear_x - env.feet_pos_b[:, :, 0], min=0.0)
    penalty = torch.sum(behind * (~contact).to(dtype=behind.dtype), dim=1)
    # Backward commands need the swing foot behind the pelvis. This term only
    # applies while the command itself is forward.
    forward = env.command_manager.get_command(command_name)[:, 0] > command_threshold
    return penalty * forward


def feet_support_ahead(
        env: RobotEnv,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        max_forward_x: float = 0.12,
        max_lateral_y: float = 0.06,
        max_rear_x: float | None = None,
        command_threshold: float = 0.1,
) -> torch.Tensor:
    """How far the stance midpoint leaves a box around the pelvis.

    Positions are expressed in a yaw-only frame, so a pitched or rolled torso
    does not hide the offset. ``max_forward_x`` limits feet in front of the
    pelvis. ``max_rear_x`` limits feet behind it and defaults to the same
    value. Lateral offset uses ``max_lateral_y``. The value is the sum of the
    two excesses, in metres.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    asset: Articulation = env.scene["robot"]
    feet_w = asset.data.body_pos_w[:, sensor_cfg.body_ids]
    delta = feet_w - asset.data.root_pos_w.unsqueeze(1)
    n, n_feet, _ = delta.shape
    yaw = yaw_quat(asset.data.root_quat_w).unsqueeze(1).expand(-1, n_feet, -1).reshape(-1, 4)
    flat = quat_apply_inverse(yaw, delta.reshape(-1, 3)).view(n, n_feet, 3)
    stance = contact.to(dtype=flat.dtype)
    count = stance.sum(dim=1)
    mean_x = torch.sum(flat[:, :, 0] * stance, dim=1) / count.clamp(min=1.0)
    mean_y = torch.sum(flat[:, :, 1] * stance, dim=1) / count.clamp(min=1.0)
    rear_limit = max_forward_x if max_rear_x is None else max_rear_x
    ahead = torch.clamp(mean_x - max_forward_x, min=0.0)
    behind = torch.clamp(-mean_x - rear_limit, min=0.0)
    excess = ahead + behind + torch.clamp(mean_y.abs() - max_lateral_y, min=0.0)
    excess = excess * (count > 0)
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return excess * moving


def feet_ground_parallel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Variance of sole-sample heights, summed over the feet."""
    asset: Articulation = env.scene[asset_cfg.name]
    pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w[:, asset_cfg.body_ids]
    heights = _sole_points_w(pos, quat)[..., 2]
    return torch.var(heights, dim=-1, unbiased=False).sum(dim=1)


def feet_parallel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Variance of the lateral separation across the five sole samples."""
    asset: Articulation = env.scene[asset_cfg.name]
    pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    quat = asset.data.body_quat_w[:, asset_cfg.body_ids]
    points_w = _sole_points_w(pos, quat)
    n, _, n_pts, _ = points_w.shape
    root_pos = asset.data.root_pos_w.view(n, 1, 1, 3)
    root_quat = asset.data.root_quat_w.view(n, 1, 1, 4).expand(-1, 2, n_pts, -1).reshape(-1, 4)
    delta = (points_w - root_pos).reshape(-1, 3)
    points_b = quat_apply_inverse(root_quat, delta).view(n, 2, n_pts, 3)
    separation = points_b[:, 0, :, 1] - points_b[:, 1, :, 1]
    return torch.var(separation, dim=-1, unbiased=False)


def contact_momentum(
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Sum of vertical foot speed times vertical contact force."""
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    vel_z = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
    force_z = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    return torch.sum(torch.abs(vel_z * force_z), dim=1)


def feet_air_time(
        env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    # Peak at the target swing time. A missed or endless swing scores zero
    # instead of a permanent penalty that never pays for landing.
    shaped = (threshold - torch.abs(last_air_time - threshold)).clamp(min=0.0)
    reward = torch.sum(shaped * first_contact, dim=1)
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.01
    return reward


def feet_contact_time(
        env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    shaped = (threshold - torch.abs(last_contact_time - threshold)).clamp(min=0.0)
    reward = torch.sum(shaped * first_air, dim=1)
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.01
    return reward


def feet_swing_time(
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        command_threshold: float = 0.10,
        air_full_min: float = 0.20,
        air_full_max: float = 1.0,
        air_zero_min: float = 0.05,
        air_zero_max: float = 1.20,
) -> torch.Tensor:
    """Pure flat-ground swing-time window without any terrain-height logic."""
    if not 0.0 <= air_zero_min < air_full_min < air_full_max < air_zero_max:
        raise ValueError("air-time bounds must be ordered: zero < full < full < zero")
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    swing = ~contact
    any_swing = swing.any(dim=1)
    moving = env.command_manager.get_command(command_name)[:, 0] > command_threshold
    swing_air = torch.where(swing, air_time, torch.zeros_like(air_time)).max(dim=1).values
    score = (
        ((swing_air - air_zero_min) / (air_full_min - air_zero_min)).clamp(0.0, 1.0)
        * ((air_zero_max - swing_air) / (air_zero_max - air_full_max)).clamp(0.0, 1.0)
    )
    return score * any_swing.to(score.dtype) * moving


def feet_gait(
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        period: float = 0.8,
        offset: tuple[float, float] = (0.0, 0.5),
        stance_ratio: float = 0.6,
        command_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward foot contact that follows an alternating clock.

    Matches the G1 ``feet_gait`` used by Unitree RL Lab: period about 0.8 s and
    a half-period offset between the feet. Stance is the first ``stance_ratio``
    of each foot's phase. Both-feet support and a permanently lifted foot miss
    the clock.
    """
    if period <= 0.0 or not 0.0 < stance_ratio < 1.0:
        raise ValueError("period must be positive and stance_ratio must be in (0, 1).")
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    n_feet = int(contact.shape[1])
    if len(offset) != n_feet:
        raise ValueError(f"offset has {len(offset)} entries for {n_feet} feet.")
    phase0 = torch.remainder(env.episode_length_buf.to(dtype=contact.dtype) * env.step_dt, period) / period
    offsets = torch.tensor(offset, device=contact.device, dtype=contact.dtype).view(1, n_feet)
    phase = torch.remainder(phase0.unsqueeze(1) + offsets, 1.0)
    stance = phase < stance_ratio
    match = (contact == stance).to(dtype=torch.float32).mean(dim=1)
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return match * moving


def air_time_variance_penalty(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    air_time_var = torch.var(torch.clip(last_air_time, max=0.5), dim=1, unbiased=False)
    contact_time_var = torch.var(torch.clip(last_contact_time, max=0.5), dim=1, unbiased=False)
    air_contact_var = 0.25 * torch.mean(torch.square(last_air_time - last_contact_time), dim=1)
    reward = air_time_var + contact_time_var + air_contact_var
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.01
    return reward


def feet_air_vel_norm(env, sensor_cfg: SceneEntityCfg,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]

    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * (~contacts), dim=1)
    return reward


def feet_swing_height(
        env: RobotEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        target_feet_height: float = -0.67,
        height_std: float = 0.10,
) -> torch.Tensor:
    """Reward lifting each swinging foot to a useful stair-clearing height."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0

    env.update_feet_state()
    feet_height_b = env.feet_pos_b[:, :, 2]
    height_score = torch.exp(-torch.square((feet_height_b - target_feet_height) / height_std))
    swing = ~contacts
    swing_count = swing.sum(dim=1).clamp(min=1)
    reward = torch.sum(height_score * swing, dim=1) / swing_count
    moving = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.15
    return reward * moving


def _scanner_world_aligned(sensor) -> bool:
    """True when the height scanner grid follows world axes instead of the torso."""
    cfg = getattr(sensor, "cfg", None)
    return str(getattr(cfg, "ray_alignment", "yaw")) == "world"


def _relative_to_pelvis(
        points_w: torch.Tensor,
        root_pos_w: torch.Tensor,
        root_quat_w: torch.Tensor,
        world_aligned: bool,
) -> torch.Tensor:
    """Points relative to the pelvis, in the stair frame.

    A world-aligned scanner already spans world +x, which is the stair
    direction, so the offsets are used as they are. A yaw- or base-aligned
    scanner is rotated back by the root orientation, which is what the
    previous code assumed and what a locked face still needs.
    """
    delta = points_w - root_pos_w.unsqueeze(1)
    if world_aligned:
        return delta
    ray_quat = root_quat_w.unsqueeze(1).expand(-1, points_w.shape[1], -1)
    return quat_apply_inverse(ray_quat.reshape(-1, 4), delta.reshape(-1, 3)).view_as(points_w)


def feet_stair_clearance(
        env: RobotEnv,
        command_name: str,
        foot_sensor_cfg: SceneEntityCfg,
        terrain_sensor_cfg: SceneEntityCfg,
        clearance: float = 0.03,
        descend_clearance: float = 0.02,
        min_rise: float = 0.01,
        rise_for_full_weight: float = 0.08,
        height_std: float = 0.06,
        front_x_min: float = 0.05,
        front_x_max: float = 1.05,
        command_threshold: float = 0.10,
        air_full_min: float = 0.20,
        air_full_max: float = 1.0,
        air_zero_min: float = 0.05,
        air_zero_max: float = 1.20,
        use_height_target: bool = True,
) -> torch.Tensor:
    """Reward swing-foot air time; optionally also clear the next tread height.

    Air window (always): full between ``air_full_min`` and ``air_full_max``,
    zero at ``air_zero_min`` / ``air_zero_max``. Past ``air_zero_max`` pays
    nothing.

    When ``use_height_target`` is True (legacy), climbing targets the upcoming
    tread plus ``clearance`` and descending uses ``descend_clearance``, gated
    by detected step/drop size. When False, only the air-time window is scored
    (stairs currently keep the window, drop the tread height target).
    """
    if not 0.0 <= air_zero_min < air_full_min < air_full_max < air_zero_max:
        raise ValueError("air-time bounds must be ordered: zero < full < full < zero")

    contact_sensor: ContactSensor = env.scene.sensors[foot_sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, foot_sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    air_idx = getattr(env, "_stair_foot_air_idx", None)
    if air_idx is None:
        sensor_names = list(contact_sensor.body_names)
        robot_names = list(env.asset.body_names)
        air_idx = torch.tensor(
            [sensor_names.index(robot_names[int(i)]) for i in env.feet_id_b],
            dtype=torch.long,
            device=env.device,
        )
        env._stair_foot_air_idx = air_idx
    air_time = contact_sensor.data.current_air_time[:, air_idx]
    swing = ~contact
    any_swing = swing.any(dim=1)
    moving_forward = env.command_manager.get_command(command_name)[:, 0] > command_threshold

    def _air_score(swing_air: torch.Tensor) -> torch.Tensor:
        return (
            ((swing_air - air_zero_min) / (air_full_min - air_zero_min)).clamp(0.0, 1.0)
            * ((air_zero_max - swing_air) / (air_zero_max - air_full_max)).clamp(0.0, 1.0)
        )

    if not use_height_target:
        # Longest current swing air among feet in the air.
        swing_air = torch.where(swing, air_time, torch.zeros_like(air_time)).max(dim=1).values
        return _air_score(swing_air) * any_swing.to(air_time.dtype) * moving_forward

    if rise_for_full_weight <= min_rise:
        raise ValueError("rise_for_full_weight must be greater than min_rise")
    if not 0.0 < front_x_min < front_x_max:
        raise ValueError("front_x_min and front_x_max must be positive and ordered")

    terrain_sensor = env.scene[terrain_sensor_cfg.name]
    hits_w = terrain_sensor.data.ray_hits_w
    root_pos_w = env.asset.data.root_pos_w
    root_quat_w = env.asset.data.root_quat_w
    hits_b = _relative_to_pelvis(
        hits_w, root_pos_w, root_quat_w, _scanner_world_aligned(terrain_sensor)
    )

    valid = torch.isfinite(hits_w).all(dim=-1)
    lane = torch.abs(hits_b[:, :, 1]) < 0.25
    front = valid & lane & (hits_b[:, :, 0] > front_x_min) & (hits_b[:, :, 0] < front_x_max)
    under = valid & lane & (hits_b[:, :, 0] > -0.25) & (hits_b[:, :, 0] < 0.05)
    missing = torch.full_like(hits_w[:, :, 2], float("nan"))
    ground_height = torch.nan_to_num(
        torch.where(under, hits_w[:, :, 2], missing).nanmedian(dim=1).values,
        nan=0.0,
    )
    ground = ground_height.unsqueeze(1)
    rising = front & (hits_w[:, :, 2] > ground + min_rise)
    falling = front & (hits_w[:, :, 2] < ground - min_rise)
    forward_x = torch.where(rising, hits_b[:, :, 0], torch.full_like(hits_b[:, :, 0], float("inf")))
    fall_x = torch.where(falling, hits_b[:, :, 0], torch.full_like(hits_b[:, :, 0], float("inf")))
    nearest_x = forward_x.min(dim=1).values
    nearest_fall_x = fall_x.min(dim=1).values
    has_step = torch.isfinite(nearest_x)
    has_drop = torch.isfinite(nearest_fall_x)
    use_drop = has_drop & (~has_step | (nearest_fall_x < nearest_x))
    nearest_x = torch.where(has_step, nearest_x, torch.zeros_like(nearest_x))
    nearest_fall_x = torch.where(has_drop, nearest_fall_x, torch.zeros_like(nearest_fall_x))
    on_riser = rising & ((hits_b[:, :, 0] - nearest_x.unsqueeze(1)).abs() < 0.08)
    on_drop = falling & ((hits_b[:, :, 0] - nearest_fall_x.unsqueeze(1)).abs() < 0.08)
    step_z_raw = torch.where(on_riser, hits_w[:, :, 2], missing).nanmedian(dim=1).values
    drop_z_raw = torch.where(on_drop, hits_w[:, :, 2], missing).nanmedian(dim=1).values
    step_z = torch.where(torch.isfinite(step_z_raw), step_z_raw, ground_height)
    drop_z = torch.where(torch.isfinite(drop_z_raw), drop_z_raw, ground_height)
    rise = (step_z - ground_height).clamp(min=0.0)
    drop = (ground_height - drop_z).clamp(min=0.0)
    target_z = torch.where(use_drop, drop_z + descend_clearance, step_z + clearance)
    feature_size = torch.where(use_drop, drop, rise)

    feet_z_w = env.asset.data.body_pos_w[:, env.feet_id_b, 2]
    # Climbing scores the lower swing foot. Descending scores the higher swing
    # foot. Air time is taken from that same foot.
    swing_or_all = swing | ~any_swing.unsqueeze(-1)
    low_z = torch.where(swing_or_all, feet_z_w, torch.full_like(feet_z_w, float("inf")))
    high_z = torch.where(swing_or_all, feet_z_w, torch.full_like(feet_z_w, float("-inf")))
    climb_z, climb_idx = low_z.min(dim=1)
    descend_z, descend_idx = high_z.max(dim=1)
    foot_z = torch.where(use_drop, descend_z, climb_z)
    chosen = torch.where(use_drop, descend_idx, climb_idx).unsqueeze(-1)
    swing_air = air_time.gather(1, chosen).squeeze(-1)
    deficit = torch.where(use_drop, (foot_z - target_z).clamp(min=0.0), (target_z - foot_z).clamp(min=0.0))
    height_score = torch.exp(-torch.square(deficit / height_std))
    size_weight = ((feature_size - min_rise) / (rise_for_full_weight - min_rise)).clamp(0.0, 1.0)
    air_score = _air_score(swing_air)
    has_feature = has_step | has_drop
    return (
        height_score
        * size_weight
        * air_score
        * any_swing.to(height_score.dtype)
        * has_feature.to(height_score.dtype)
        * moving_forward
    )


def feet_sole_on_tread(
        env: RobotEnv,
        sensor_cfg: SceneEntityCfg,
        terrain_sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        support_tol: float = 0.025,
        match_radius: float = 0.08,
) -> torch.Tensor:
    """Share of a planted sole that is still off the tread it stepped onto.

    Each sole sample takes the terrain height under it. Samples on one flat
    surface match the highest terrain under that foot. A heel or toe left
    over the lower step does not, so a toe-only plant scores high. The value
    is positive and takes a negative weight. Flat ground scores zero.
    """
    if support_tol <= 0.0 or match_radius <= 0.0:
        raise ValueError("support_tol and match_radius must be positive.")
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    sole = _sole_points_w(
        asset.data.body_pos_w[:, asset_cfg.body_ids],
        asset.data.body_quat_w[:, asset_cfg.body_ids],
    )
    hits = env.scene[terrain_sensor_cfg.name].data.ray_hits_w
    hits_xy = hits[..., :2]
    hits_z = hits[..., 2]
    valid = torch.isfinite(hits).all(dim=-1)
    n, n_feet, n_pts, _ = sole.shape
    terrain_z = sole.new_empty(n, n_feet, n_pts)
    near = torch.empty(n, n_feet, n_pts, dtype=torch.bool, device=sole.device)
    for point in range(n_pts):
        dist = torch.linalg.vector_norm(sole[:, :, point, :2].unsqueeze(2) - hits_xy.unsqueeze(1), dim=-1)
        dist = torch.where(valid.unsqueeze(1), dist, torch.full_like(dist, float("inf")))
        nearest = dist.argmin(dim=-1)
        terrain_z[:, :, point] = hits_z.gather(1, nearest)
        near[:, :, point] = dist.gather(-1, nearest.unsqueeze(-1)).squeeze(-1) <= match_radius
    tread_z = terrain_z.masked_fill(~near, float("-inf")).amax(dim=-1)
    on_tread = near & torch.isfinite(tread_z).unsqueeze(-1) & ((tread_z.unsqueeze(-1) - terrain_z) <= support_tol)
    shortfall = 1.0 - on_tread.to(sole.dtype).mean(dim=-1)
    stance = contact.to(shortfall.dtype)
    return torch.sum(shortfall * stance, dim=1) / stance.sum(dim=1).clamp(min=1.0)


def feet_edge_penalty(
        env: ManagerBasedRLEnv,
        terrain_sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        edge_height_threshold: float = 0.035,
        edge_radius: float = 0.05,
        tolerance: float = 1e-4,
        max_edges: int = 128,
        grid_size: tuple[int, int] = (33, 17),
        foot_x_range: tuple[float, float] = (-0.025, 0.12),
        foot_y_range: tuple[float, float] = (-0.03, 0.03),
        foot_z_range: tuple[float, float] = (-0.04, 0.0),
        foot_grid_size: tuple[int, int, int] = (5, 3, 2),
) -> torch.Tensor:
    """Penalize fast volume points that penetrate detected terrain edges.

    This is the G1-compatible form of the *Hiking in the Wild* foothold
    penalty. The upstream implementation detects sharp mesh edges and queries
    a volume-points sensor against edge cylinders. G1 already has a dense
    height scanner, so adjacent scanner hits are used as the edge detector and
    the same volume-point/cylinder query is performed in the robot base frame.
    The returned value is positive and should be configured with a negative
    reward weight:

    ``sum_i 1[d_i > tolerance] * (||v_i|| + 1e-6) * d_i``.
    """
    if edge_height_threshold < 0.0 or edge_radius <= 0.0 or max_edges <= 0:
        raise ValueError("edge_height_threshold and edge_radius must be non-negative and max_edges must be positive.")
    if len(grid_size) != 2 or min(grid_size) < 2:
        raise ValueError("grid_size must contain two dimensions of at least two rays.")
    if len(foot_grid_size) != 3 or min(foot_grid_size) < 1:
        raise ValueError("foot_grid_size must contain three positive dimensions.")

    asset: Articulation = env.scene[asset_cfg.name]
    terrain_sensor = env.scene[terrain_sensor_cfg.name]
    hits_w = terrain_sensor.data.ray_hits_w
    num_envs = hits_w.shape[0]
    ray_count = hits_w.shape[1]
    grid_x, grid_y = grid_size
    if ray_count != grid_x * grid_y:
        # A mismatched scanner should not make training fail. It simply has
        # no edge evidence until the configured scanner resolution is fixed.
        return torch.zeros(num_envs, device=hits_w.device, dtype=hits_w.dtype)

    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w
    hits_b = _relative_to_pelvis(
        hits_w, root_pos_w, root_quat_w, _scanner_world_aligned(terrain_sensor)
    ).view(num_envs, grid_x, grid_y, 3)
    valid = torch.isfinite(hits_b).all(dim=-1)

    # Every adjacent pair of valid rays is a short terrain-edge candidate.
    x_start, x_end = hits_b[:, :-1, :, :].reshape(num_envs, -1, 3), hits_b[:, 1:, :, :].reshape(num_envs, -1, 3)
    x_valid = valid[:, :-1, :] & valid[:, 1:, :]
    x_strength = torch.abs(x_end[..., 2] - x_start[..., 2])
    x_strength = torch.where(x_valid.reshape(num_envs, -1) & (x_strength > edge_height_threshold), x_strength, -torch.inf)

    y_start, y_end = hits_b[:, :, :-1, :].reshape(num_envs, -1, 3), hits_b[:, :, 1:, :].reshape(num_envs, -1, 3)
    y_valid = valid[:, :, :-1] & valid[:, :, 1:]
    y_strength = torch.abs(y_end[..., 2] - y_start[..., 2])
    y_strength = torch.where(y_valid.reshape(num_envs, -1) & (y_strength > edge_height_threshold), y_strength, -torch.inf)

    edge_start = torch.cat((x_start, y_start), dim=1)
    edge_end = torch.cat((x_end, y_end), dim=1)
    edge_strength = torch.cat((x_strength, y_strength), dim=1)
    edge_count = edge_strength.shape[1]
    select_count = min(max_edges, edge_count)
    strength, edge_ids = torch.topk(edge_strength, k=select_count, dim=1)
    batch_ids = torch.arange(num_envs, device=hits_b.device).unsqueeze(1)
    edge_start = edge_start[batch_ids, edge_ids]
    edge_end = edge_end[batch_ids, edge_ids]
    edge_valid = torch.isfinite(strength)
    # Do not let NaN/Inf coordinates from invalid scanner rays contaminate the
    # distance calculation before the validity mask is applied.
    edge_start = torch.where(edge_valid.unsqueeze(-1), edge_start, torch.zeros_like(edge_start))
    edge_end = torch.where(edge_valid.unsqueeze(-1), edge_end, torch.zeros_like(edge_end))

    # Match the official G1 volume-point footprint while keeping the G1 term
    # independent of a custom sensor class.
    x = torch.linspace(*foot_x_range, foot_grid_size[0], device=hits_b.device, dtype=hits_b.dtype)
    y = torch.linspace(*foot_y_range, foot_grid_size[1], device=hits_b.device, dtype=hits_b.dtype)
    z = torch.linspace(*foot_z_range, foot_grid_size[2], device=hits_b.device, dtype=hits_b.dtype)
    local_points = torch.stack(torch.meshgrid(x, y, z, indexing="ij"), dim=-1).reshape(-1, 3)
    body_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    body_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids]
    body_lin_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids]
    body_ang_vel_w = asset.data.body_ang_vel_w[:, asset_cfg.body_ids]
    num_bodies = body_pos_w.shape[1]
    point_count = local_points.shape[0]
    local_points = local_points.view(1, 1, point_count, 3).expand(num_envs, num_bodies, -1, -1)
    body_quat_w = body_quat_w.unsqueeze(2).expand(-1, -1, point_count, -1)
    rotated_offset_w = quat_apply(body_quat_w, local_points)
    points_w = body_pos_w.unsqueeze(2) + rotated_offset_w
    points_vel_w = body_lin_vel_w.unsqueeze(2) + torch.linalg.cross(
        body_ang_vel_w.unsqueeze(2), rotated_offset_w, dim=-1
    )
    points_b = quat_apply_inverse(
        root_quat_w.unsqueeze(1).unsqueeze(2).expand_as(body_quat_w),
        points_w - root_pos_w.unsqueeze(1).unsqueeze(2),
    ).flatten(1, 2)
    points_speed = torch.linalg.vector_norm(points_vel_w, dim=-1).flatten(1, 2)

    # Distance from every foot volume point to the nearest selected edge
    # segment, equivalent to the edge-cylinder penetration query.
    segment = edge_end - edge_start
    segment_norm_sq = torch.sum(torch.square(segment), dim=-1).clamp_min(1e-8)
    point_to_start = points_b.unsqueeze(2) - edge_start.unsqueeze(1)
    projection = torch.sum(point_to_start * segment.unsqueeze(1), dim=-1) / segment_norm_sq.unsqueeze(1)
    projection = projection.clamp(0.0, 1.0)
    nearest = edge_start.unsqueeze(1) + projection.unsqueeze(-1) * segment.unsqueeze(1)
    distance = torch.linalg.vector_norm(points_b.unsqueeze(2) - nearest, dim=-1)
    penetration = (edge_radius - distance).clamp_min(0.0) * edge_valid.unsqueeze(1)
    penetration = penetration.max(dim=-1).values
    active = (penetration > tolerance).to(points_speed.dtype)
    return torch.sum(active * (points_speed + 1e-6) * penetration, dim=1)


def feet_acc_norm(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_acc = asset.data.body_lin_acc_w[:, asset_cfg.body_ids]
    return torch.sum(feet_acc.norm(dim=-1), dim=1)


def feet_vel_norm(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids]
    return torch.sum(feet_vel.norm(dim=-1), dim=1)


def feet_stumble_norm(
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        horizontal_ratio: float = 5.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # 水平方向力 (X, Y)
    horizontal_force = torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids, :2], dim=-1).max(dim=1).values
    # 垂直方向力 (Z)
    vertical_force = torch.abs(net_contact_forces[:, :, sensor_cfg.body_ids, 2]).max(dim=1).values
    # PIM Table I uses 3. Other tasks keep the previous ratio of 5.
    stumble_condition = horizontal_force > horizontal_ratio * vertical_force
    # 判断每个环境中是否有任意一个脚部满足这个条件
    stumble = torch.any(stumble_condition, dim=-1)  # [num_envs], dtype: bool
    return stumble


def feet_clearance_l2(
        env: RobotEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        target_feet_height=-0.23,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0

    env.update_feet_state()
    feet_vel_xy_b = torch.norm(env.feet_vel_b[:, :, :2], dim=-1, p=0.5)
    feet_height_b = env.feet_pos_b[:, :, 2]
    height_error = torch.square(torch.clip(feet_height_b - target_feet_height, max=0.0))
    reward = torch.sum(~contacts * height_error * feet_vel_xy_b, dim=-1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.01
    return reward


def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    # Penalize feet sliding
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]

    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def feet_slip(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Foot speed on contacts that are no longer new.

    PIM writes this as ``|v|`` times the negation of the new-contact indicator.
    The touchdown frame itself is not penalized.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 1.0
    new_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    established = in_contact & ~new_contact
    asset: Articulation = env.scene[asset_cfg.name]
    speed = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :].norm(dim=-1)
    return torch.sum(speed * established, dim=1)


def feet_contact_force_excess(
        env: RobotEnv,
        sensor_cfg: SceneEntityCfg,
        body_weight_scale: float = 1.0,
) -> torch.Tensor:
    """Positive part of each foot's vertical force above ``body_weight_scale`` times weight.

    PIM's threshold ``F_th`` is not given. One body weight is the single-support load,
    so quiet stance stays near zero and impacts are what this term sees.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force_z = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp(min=0.0)
    limit = env.masses * 9.81 * float(body_weight_scale)
    return torch.sum(torch.relu(force_z - limit.unsqueeze(1)), dim=1)


"""
dynamic floating base
"""


def dynamic_floating_base_l2(
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize floating-base residual torques in generalized coordinates.

    Kept for Go2-style ``M ddq + C + G - J^T F`` checks. G1 stairs use
    :func:`dynamic_com_momentum_l2` instead (foot forces ↔ system COM momentum).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    base_body_id = asset_cfg.body_ids[0]
    feet_body_id = asset_cfg.body_ids[1:]

    mat_A = asset.root_physx_view.get_generalized_mass_matrices()
    vec_C = asset.root_physx_view.get_coriolis_and_centrifugal_compensation_forces()
    vec_G = asset.root_physx_view.get_gravity_compensation_forces()

    mat_J = asset.root_physx_view.get_jacobians()[:, feet_body_id, :3]
    mat_J = mat_J.reshape(mat_J.shape[0], -1, mat_J.shape[-1])
    mat_J_trans = mat_J.transpose(1, 2)

    feet_forces = torch.mean(contact_sensor.data.net_forces_w_history, dim=1)[:, sensor_cfg.body_ids]
    feet_forces = feet_forces.reshape(feet_forces.shape[0], -1).unsqueeze(2)

    base_acc = asset.data.body_acc_w[:, base_body_id].squeeze(1)

    ddq = torch.cat([base_acc, asset.data.joint_acc], dim=-1).unsqueeze(2)

    tau = (
            torch.bmm(mat_A, ddq)
            + vec_C.unsqueeze(2)
            + vec_G.unsqueeze(2)
            - torch.bmm(mat_J_trans, feet_forces)
    ).squeeze(2)
    reward_base = torch.sum(torch.square(tau[:, :6]), dim=1)
    reward_joint = torch.sum(torch.square(tau[:, 6:]), dim=1)
    return reward_base + 0.1 * reward_joint


def dynamic_com_momentum_l2(
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        gravity: float = 9.81,
) -> torch.Tensor:
    """Penalize inverted-pendulum COM force residual.

    Humanoid locomotion is treated as a point-mass at the system COM:
    ``m a_com - Σ F_foot - m g``. Angular momentum about the COM is not
    penalized (assumed small / handled by other terms).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    mass = total_mass(asset)
    com_lin_acc = mass_weighted_com(asset.data.body_acc_w[..., :3], link_masses(asset))
    lin_mom_dot = mass.unsqueeze(-1) * com_lin_acc

    feet_forces = torch.mean(contact_sensor.data.net_forces_w_history, dim=1)[:, sensor_cfg.body_ids]
    force_sum = torch.sum(feet_forces, dim=1)
    grav = torch.zeros_like(force_sum)
    grav[:, 2] = -float(gravity)
    res_lin = lin_mom_dot - force_sum - mass.unsqueeze(-1) * grav
    return torch.sum(torch.square(res_lin), dim=1)


def support_force_z_axis_norm(
        env: RobotEnv,
        sensor_cfg: SceneEntityCfg,
        gravity=9.81,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    feet_id = sensor_cfg.body_ids

    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    feet_forces = torch.mean(net_contact_forces, dim=1)[:, feet_id]
    total_z_force = torch.sum(feet_forces[:, :, 2], dim=-1)

    reward = torch.any(contacts, dim=1).to(torch.float32) * torch.abs(total_z_force - env.masses * gravity)
    return reward


"""
stand still
"""


def stand_still_joint_deviation_l1(
        env, command_name: str, command_threshold: float = 0.06, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize offsets from the default joint positions when the command is very small."""
    command = env.command_manager.get_command(command_name)
    # Penalize motion when command is nearly zero.
    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.norm(command, dim=1) < command_threshold)


def descent_drop(
        env: RobotEnv,
        command_name: str,
        command_threshold: float = 0.1,
        stand_height: float = G1_SPAWN_HEIGHT,
        max_drop: float = 1.0,
        upright_z: float = -0.90,
        min_forward: float = 0.3,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """How far the robot has really stepped down from the spawn landing, in metres.

    Upright pyramids and the straight descent spawn on their high landing, so
    their origin sits at the top surface. Two things have to be true: a foot
    has reached a lower tread (``drop_feet``) and the pelvis has come down with
    it (``drop_body``). The score is the smaller of the two, so neither half
    alone earns anything:

    - crouching on the landing lowers the pelvis but leaves the feet high;
    - dangling one foot over the edge lowers a foot while the body stays up.

    Folding over the edge also fails ``upright_z``. A pyramid also descends to
    its sides, so the pelvis must be ``min_forward`` metres ahead of the spawn,
    along the heading it faces. Otherwise walking off the side of a pyramid
    would pay the same as descending it. Inverted pyramids and flat tiles spawn
    at or below their tile and score zero.
    """
    if max_drop <= 0.0 or stand_height <= 0.0:
        raise ValueError("max_drop and stand_height must be positive.")
    if min_forward < 0.0:
        raise ValueError("min_forward must be non-negative.")
    asset: Articulation = env.scene[asset_cfg.name]
    origin = env.scene.env_origins
    on_descent = origin[:, 2] > 0.05
    # The ankle link sits about 4 cm above the sole, so a planted foot reads
    # a little above the tread it stands on. One 4 cm tread is well clear of it.
    lowest_foot = asset.data.body_pos_w[:, env.feet_id_b, 2].min(dim=1).values
    drop_feet = (origin[:, 2] - lowest_foot).clamp(min=0.0, max=float(max_drop))
    pelvis_rel = asset.data.root_pos_w[:, 2] - origin[:, 2]
    drop_body = (float(stand_height) - pelvis_rel).clamp(min=0.0, max=float(max_drop))
    drop = torch.minimum(drop_feet, drop_body)
    upright = asset.data.projected_gravity_b[:, 2] < float(upright_z)
    forward = asset.data.root_pos_w[:, 0] - origin[:, 0]
    ahead = forward > float(min_forward)
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.vector_norm(command[:, :2], dim=1) > float(command_threshold)
    return drop * (on_descent & upright & ahead & moving).to(drop.dtype)
