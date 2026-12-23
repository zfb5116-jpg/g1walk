"""Flat-first locomotion rewards with relaxed step timing for Unitree G1.

Ported from H2 ``balanced_rewards.py`` and adapted to G1 physical dimensions
(standing pelvis height 0.751 m, narrower stance width, and per-joint hardware
torque limits). Legacy stair/V4 terms remain untouched in ``rewards.py``.
"""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from ..assets import G1_STANCE_HEIGHT
from .com import com_ang_vel_b, com_lin_vel_w
from .rewards import _sole_points_w


def window_score(time, zero_min, full_min, full_max, zero_max):
    if not 0 <= zero_min < full_min <= full_max < zero_max:
        raise ValueError("Timing window must have ordered, non-negative bounds")
    return ((time - zero_min) / (full_min - zero_min)).clamp(0, 1) * (
        (zero_max - time) / (zero_max - full_max)
    ).clamp(0, 1)


def movement_gate(command):
    """Linear and angular commands have separate units and thresholds."""
    walk = ((command[:, :2].norm(dim=1) - 0.03) / 0.07).clamp(0, 1)
    turn = ((command[:, 2].abs() - 0.10) / 0.20).clamp(0, 1)
    return torch.maximum(walk, turn)


def _heading_error(env, command_name):
    """Only heading-controlled, non-standing commands have a world reference."""
    term = env.command_manager.get_term(command_name)
    delta = term.heading_target - env.scene["robot"].data.heading_w
    active = term.is_heading_env & ~term.is_standing_env
    return torch.atan2(delta.sin(), delta.cos()), active


def _target_velocity_xy(velocity_w, heading):
    x, y = velocity_w[:, 0], velocity_w[:, 1]
    c, s = heading.cos(), heading.sin()
    return torch.stack((c * x + s * y, -s * x + c * y), dim=1)


def _heading_mix(error, active, full_angle, turn_angle):
    # Keep local commands during large turns, where the yaw controller saturates.
    return active * ((turn_angle - error.abs()) / (turn_angle - full_angle)).clamp(0, 1)


def heading_error_l2(env, command_name, cap):
    error, active = _heading_error(env, command_name)
    return error.clamp(-cap, cap).square() * active


def target_lateral_l2(env, command_name, full_angle, turn_angle):
    """Penalize lateral error, allowing nonzero commanded sidesteps."""
    term = env.command_manager.get_term(command_name)
    error, active = _heading_error(env, command_name)
    vel = _target_velocity_xy(com_lin_vel_w(env.scene["robot"]), term.heading_target)
    return (vel[:, 1] - term.command[:, 1]).square() * _heading_mix(
        error, active, full_angle, turn_angle
    )


def joint_tor_limits_per_joint(
    env,
    soft_ratio: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize torques above ``soft_ratio`` of each G1 actuator's own effort limit.

    Unlike H2's scalar 360 N·m limit, G1 motors span 5 N·m (wrists) to 139 N·m
    (knees), so per-joint limits are required for real-robot torque safety.
    """
    asset = env.scene[asset_cfg.name]
    limits = asset.data.joint_effort_limits[:, asset_cfg.joint_ids]
    out_of_limits = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids]) - limits * soft_ratio
    out_of_limits = out_of_limits.clamp(min=0.0, max=1.0)
    return torch.sum(out_of_limits, dim=1)


class VelocityTracking(ManagerTermBase):
    """Track XY commands, including zero, and measure errors for promotion."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # samples, xy error, relative xy error, moving samples, yaw error,
        # relative yaw error, turning samples
        self.stats = torch.zeros(env.num_envs, 7, device=env.device)
        self.straight = torch.zeros(env.num_envs, 3, device=env.device)

    def __call__(self, env, command_name, full_angle, turn_angle, std=0.35):
        term = env.command_manager.get_term(command_name)
        command = term.command
        robot = env.scene["robot"]
        delta, active = _heading_error(env, command_name)
        mix = _heading_mix(delta, active, full_angle, turn_angle)
        velocity_w = com_lin_vel_w(robot)
        target_xy = _target_velocity_xy(velocity_w, term.heading_target)
        local_xy = quat_apply_inverse(robot.data.root_quat_w, velocity_w)[:, :2]
        # Blend squared errors rather than velocities: two opposing errors must
        # not cancel when a newly sampled heading calls for a large turn.
        target_sq = (target_xy - command[:, :2]).square().sum(dim=1)
        local_sq = (local_xy - command[:, :2]).square().sum(dim=1)
        error_sq = torch.lerp(local_sq, target_sq, mix)
        error = error_sq.sqrt()
        yaw_error = (com_ang_vel_b(robot)[:, 2] - command[:, 2]).abs()
        straight = (
            active
            & (command[:, 0] > 0.3)
            & (command[:, 1].abs() < 0.05)
            & (command[:, 2].abs() < 0.1)
        )
        self.straight[:, 0] += straight
        self.straight[:, 1] += delta.abs().rad2deg() * straight
        self.straight[:, 2] += (target_xy[:, 1] - command[:, 1]).abs() * straight
        speed = command[:, :2].norm(dim=1)
        walk = speed > 0.05
        turn = command[:, 2].abs() > 0.15
        self.stats[:, 0] += 1
        self.stats[:, 1] += error
        self.stats[:, 2] += error / speed.clamp_min(0.1) * walk
        self.stats[:, 3] += walk
        self.stats[:, 4] += yaw_error
        self.stats[:, 5] += yaw_error / command[:, 2].abs().clamp_min(0.2) * turn
        self.stats[:, 6] += turn
        return torch.exp(-error_sq / (std * std))

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        s = self.stats[ids].sum(dim=0)
        if s[0] > 0:
            log = self._env.extras.setdefault("log", {})
            log["Tracking/xy_error_mps"] = s[1] / s[0]
            log["Tracking/yaw_error_radps"] = s[4] / s[0]
            straight = self.straight[ids].sum(dim=0)
            if straight[0] > 0:
                log["Tracking/straight_heading_deg"] = straight[1] / straight[0]
                log["Tracking/straight_lateral_error_mps"] = straight[2] / straight[0]
        self.stats[ids] = 0
        self.straight[ids] = 0


class MeasuredVelocityCurriculum(ManagerTermBase):
    """Promote only after full survival and measured tracking success."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.totals = torch.zeros(9, device=env.device)
        self.last_check = 0
        self.survival = 0.0

    def __call__(self, env, env_ids, reward_term_name="track_lin_vel_xy", min_episodes=4096):
        term = env.reward_manager.get_term_cfg(reward_term_name).func
        s = term.stats[env_ids]
        valid = s[:, 0] > 0
        s = s[valid]
        if s.shape[0]:
            self.totals[:7] += s.sum(dim=0)
            survived = (s[:, 0] >= 0.95 * env.max_episode_length) & (
                ~env.termination_manager.terminated[env_ids][valid]
            )
            self.totals[7] += survived.sum()
            self.totals[8] += s.shape[0]
        command = env.command_manager.get_term("base_velocity").cfg
        if (
            self.totals[8] >= min_episodes
            and env.common_step_counter - self.last_check >= env.max_episode_length
        ):
            t = self.totals
            self.survival = (t[7] / t[8]).item()
            stable = self.survival >= 0.98
            linear_ok = (
                (t[1] / t[0] < 0.10)
                & (t[2] / t[3].clamp_min(1) < 0.35)
                & (t[3] > 1000)
            )
            angular_ok = (
                (t[4] / t[0] < 0.20)
                & (t[5] / t[6].clamp_min(1) < 0.5)
                & (t[6] > 1000)
            )
            if stable and linear_ok:
                for name in ("lin_vel_x", "lin_vel_y"):
                    lo, hi = getattr(command.ranges, name)
                    limit_lo, limit_hi = getattr(command.limit_ranges, name)
                    delta = 0.1 if name == "lin_vel_x" else 0.05
                    setattr(
                        command.ranges,
                        name,
                        (max(lo - delta, limit_lo), min(hi + delta, limit_hi)),
                    )
            if stable and angular_ok:
                lo, hi = command.ranges.ang_vel_z
                bounds = command.limit_ranges.ang_vel_z
                command.ranges.ang_vel_z = (
                    max(lo - 0.1, bounds[0]),
                    min(hi + 0.1, bounds[1]),
                )
            self.last_check = env.common_step_counter
            self.totals.zero_()
        return {
            "vx_max": command.ranges.lin_vel_x[1],
            "vy_max": command.ranges.lin_vel_y[1],
            "yaw_max": command.ranges.ang_vel_z[1],
            "survival": self.survival,
        }


class FootTimingWindow(ManagerTermBase):
    """Per-foot event reward; no reward for holding a foot in either mode."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.count = torch.zeros(env.num_envs, 2, device=env.device)
        self.duration = torch.zeros_like(self.count)

    def __call__(
        self,
        env,
        command_name,
        sensor_cfg: SceneEntityCfg,
        mode="air",
        bounds=(0.20, 0.32, 0.50, 0.75),
        peak=1.0,
        short_penalty=0.0,
        require_other_stance=False,
        scale_by_duration=False,
        log_min_time=0.04,
    ):
        sensor = env.scene.sensors[sensor_cfg.name]
        if mode == "air":
            event = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
            time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
        elif mode == "contact":
            event = sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
            time = sensor.data.last_contact_time[:, sensor_cfg.body_ids]
        else:
            raise ValueError(mode)
        gate = movement_gate(env.command_manager.get_command(command_name))
        # Always log steps above log_min_time (0.04s) so short-step shuffling
        # remains visible in Gait/* telemetry even when bounds[0] > 0.05s.
        valid = event & (time > log_min_time) & (gate[:, None] > 0)
        self.count += valid
        self.duration += time * valid

        if mode == "air" and require_other_stance:
            other_stance = (
                sensor.data.current_contact_time[:, sensor_cfg.body_ids].flip(dims=[1])
                > 0.04
            )
            bonus_mask = event & other_stance
        else:
            bonus_mask = event

        score = window_score(time, *bounds)
        if scale_by_duration:
            # Keep reward-per-second high across the full [full_min, full_max]
            # plateau so slower, wider strides are never out-earned by fast stepping.
            score = score * (time / max(bounds[1], 1e-3)).clamp(0.5, 1.45)
        reward = peak * (score * bonus_mask).sum(dim=1)
        if short_penalty > 0.0:
            # Penalize short/fast micro-steps (0.025s < t < bounds[0]) while
            # ignoring 1-frame (0.02s) contact sensor chatter.
            short_mask = event & (time > 0.025) & (time < bounds[0])
            short_frac = ((bounds[0] - time) / max(bounds[0], 1e-3)).clamp(0, 1)
            reward = reward - short_penalty * (short_frac * short_mask).sum(dim=1)
        return reward * gate

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        count = self.count[ids].sum(dim=0)
        duration = self.duration[ids].sum(dim=0)
        mode = self.cfg.params.get("mode", "air")
        log = self._env.extras.setdefault("log", {})
        for i, side in enumerate(("left", "right")):
            log[f"Gait/{mode}_{side}_seconds"] = duration[i] / count[i].clamp_min(1)
            log[f"Gait/{mode}_{side}_events_per_episode"] = self.count[ids, i].mean()
        self.count[ids] = 0
        self.duration[ids] = 0


def feet_both_air(env, sensor_cfg: SceneEntityCfg):
    """Penalize flight phases where both feet leave the ground simultaneously."""
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
    return (air > 0.0).all(dim=1).float()


def single_support_relaxed(env, command_name, sensor_cfg: SceneEntityCfg):
    data = env.scene.sensors[sensor_cfg.name].data
    air = data.current_air_time[:, sensor_cfg.body_ids]
    stance = data.current_contact_time[:, sensor_cfg.body_ids]
    single = (stance > 0).sum(dim=1) == 1
    both_stance = (stance > 0).all(dim=1)
    # Ramp over 0.14s so calm, longer single-leg strides earn substantially more
    # per second than fast high-cadence stepping, while prolonged holding is penalized.
    age = torch.where(stance > 0, stance, air).min(dim=1).values
    bonus = 1.0 * (age / 0.14).clamp(0, 1)
    excess = (
        (air.max(dim=1).values - 0.75).clamp_min(0)
        + (stance.max(dim=1).values - 1.10).clamp_min(0)
    ).clamp_max(1)
    # Mildly penalize dragging both feet on the floor for >0.30s while moving;
    # zero during standing (movement_gate==0) and normal <=0.30s weight transfer.
    stall_double = 0.25 * ((stance.min(dim=1).values - 0.30) / 0.25).clamp(0, 1) * both_stance
    return ((bonus - excess) * single - stall_double) * movement_gate(
        env.command_manager.get_command(command_name)
    )


def step_width_band(
    env,
    asset_cfg: SceneEntityCfg,
    min_width=0.14,
    max_width=0.38,
    wide_scale=0.25,
):
    """G1 nominal hip spacing is ~0.23 m (narrower than H2's ~0.30 m)."""
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_pos_w[:, asset_cfg.body_ids]
    delta = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), feet[:, 0] - feet[:, 1])
    width = delta[:, 1].abs()
    return (min_width - width).clamp_min(0) + wide_scale * (width - max_width).clamp_min(0)


class SupportHeightBand(ManagerTermBase):
    """Force-weighted ankle reference, smoothed on transfer; no look-ahead drop."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reference = torch.zeros(env.num_envs, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        target_height=G1_STANCE_HEIGHT,
        tolerance=0.035,
        alpha=0.2,
    ):
        asset = env.scene[asset_cfg.name]
        data = env.scene.sensors[sensor_cfg.name].data
        feet_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
        load = data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp_min(0)
        load = load * (data.current_contact_time[:, sensor_cfg.body_ids] > 0.02)
        total = load.sum(dim=1)
        support = (feet_z * load).sum(dim=1) / total.clamp_min(1)
        fallback = feet_z.min(dim=1).values
        self.reference = torch.where(self.initialized, self.reference, fallback)
        self.reference = torch.where(
            total > 1, (1 - alpha) * self.reference + alpha * support, self.reference
        )
        self.initialized[:] = True
        height = asset.data.root_pos_w[:, 2] - self.reference
        return ((height - target_height).abs() - tolerance).clamp_min(0)

    def reset(self, env_ids=None):
        self.initialized[slice(None) if env_ids is None else env_ids] = False


def orientation_band(env, roll_tolerance=0.05236, pitch_tolerance=0.13963):
    gravity = env.scene["robot"].data.projected_gravity_b
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    pitch = torch.atan2(gravity[:, 0], gravity[:, 1:].norm(dim=1))
    return (roll.abs() - roll_tolerance).clamp_min(0).square() + (
        pitch.abs() - pitch_tolerance
    ).clamp_min(0).square()


def torso_pitch_band(env, asset_cfg: SceneEntityCfg, backward, forward):
    """World pitch of the chest, positive for forward lean (wxyz quaternion)."""
    q = env.scene[asset_cfg.name].data.body_quat_w[:, asset_cfg.body_ids[0]]
    w, x, y, z = q.unbind(dim=-1)
    pitch = (2 * (w * y - z * x)).clamp(-1, 1).asin()
    return (pitch - pitch.clamp(-backward, forward)).square()


def shoulder_outward_band(env, asset_cfg: SceneEntityCfg, lower, upper):
    """Ordered left/right shoulder rolls have opposite outward signs."""
    left, right = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids].unbind(dim=1)
    outward = torch.stack((left, -right), dim=1)
    return (outward - outward.clamp(lower, upper)).square().sum(dim=1)


class WaistYawBias(ManagerTermBase):
    """Suppress persistent twist while allowing alternating stride motion."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.bias = torch.zeros(env.num_envs, device=env.device)

    def __call__(self, env, asset_cfg: SceneEntityCfg, command_name, time_constant):
        yaw = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids[0]]
        turn = env.command_manager.get_command(command_name)[:, 2].abs()
        self.bias.lerp_(yaw, env.step_dt / (time_constant + env.step_dt))
        self.bias.masked_fill_(turn > 0.2, 0.0)
        return self.bias.square()

    def reset(self, env_ids=None):
        self.bias[slice(None) if env_ids is None else env_ids] = 0


def support_sole_tilt(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    heights = _sole_points_w(
        asset.data.body_pos_w[:, asset_cfg.body_ids],
        asset.data.body_quat_w[:, asset_cfg.body_ids],
    )[..., 2]
    stance = (
        env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
        > 0.06
    )
    return (heights.var(dim=-1, unbiased=False) * stance).sum(dim=1)


def support_slip(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    stance = (
        env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
        > 0.04
    )
    velocity = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return (velocity.norm(dim=-1) * stance).sum(dim=1)
