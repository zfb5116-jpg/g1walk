"""G1 motion costs using local geometry and contact, without terrain labels.

Ported from H2 ``universal_rewards.py`` and adapted to Unitree G1's collision
hull and kinematics:
- Foot bodies: ``left_ankle_roll_link`` / ``right_ankle_roll_link``
- Sole box in URDF: origin (0.036, 0, -0.024), size (0.18, 0.054, 0.03)
  -> x in [-0.054, +0.126] m, y in [-0.027, +0.027] m, sole bottom z = -0.039 m
- Hand bodies: ``left_rubber_hand`` / ``right_rubber_hand``
"""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from ..assets import G1_SOLE_OFFSET
from .balanced_rewards import movement_gate, window_score


class ArmSwingCenter(ManagerTermBase):
    """Keep the slow component of each hand's forward offset near its shoulder."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.center = torch.zeros(env.num_envs, 2, device=env.device)
        self.stats = torch.zeros(env.num_envs, 4, device=env.device)

    def __call__(self, env, asset_cfg: SceneEntityCfg, command_name, tau, lower, upper):
        data = env.scene[asset_cfg.name].data
        ids = asset_cfg.body_ids  # torso, L/R shoulders, L/R hands
        pos = data.body_pos_w[:, ids[1:]]
        yaw = yaw_quat(data.body_quat_w[:, ids[0]])[:, None, :].expand(-1, 2, -1)
        offset = quat_apply_inverse(yaw, pos[:, 2:] - pos[:, :2])[..., 0]
        cmd = env.command_manager.get_command(command_name)
        # Fade in for forward walking, release the arms in sharp turns.
        gate = ((cmd[:, 0] - 0.1) / 0.2).clamp(0, 1) * (
            (0.6 - cmd[:, 2].abs()) / 0.3
        ).clamp(0, 1)
        self.center.lerp_(offset, env.step_dt / (tau + env.step_dt))
        self.center.masked_fill_(gate[:, None] <= 0, 0.0)
        error = self.center - self.center.clamp(lower, upper)

        # Log raw positions during forward walking, independently of filtering.
        walking = gate >= 0.99
        self.stats[:, 0] += walking
        self.stats[:, 1:3] += offset * walking[:, None]
        self.stats[:, 3] += (offset < 0).all(1) & walking
        return gate * error.square().sum(1).clamp_max(0.04)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        log = self._env.extras.setdefault("log", {})
        count, left, right, both = self.stats[ids].sum(0)
        scale = 100 / count.clamp_min(1)
        log["Arms/hand_left_cm"] = left * scale
        log["Arms/hand_right_cm"] = right * scale
        log["Arms/both_behind_pct"] = both * scale
        self.stats[ids] = 0
        self.center[ids] = 0


def sole_offsets(device):
    """Sample the G1 sole collision box in left/right ``ankle_roll_link`` frames.

    In ``g1_29dof_torsobase_simplified.urdf``, both feet have symmetric boxes:
    origin ``(0.036, 0.0, -0.024)`` and size ``(0.18, 0.054, 0.03)``, spanning
    ``x in [-0.054, +0.126] m``, ``y in [-0.027, +0.027] m``, with bottom plane
    at ``z = -0.039 m`` (``-G1_SOLE_OFFSET``).
    """
    sole_z = -float(G1_SOLE_OFFSET)
    foot_grid = [
        (x, y, sole_z)
        for x in (-0.045, -0.012, 0.021, 0.054, 0.087, 0.120)
        for y in (-0.022, 0.022)
    ]
    return torch.tensor([foot_grid, foot_grid], device=device, dtype=torch.float32)


def edge_ring_offsets(
    device,
    front_margin: float = 0.050,
    back_margin: float = 0.050,
    side_margin: float = 0.025,
):
    """Exterior foothold safety ring around the G1 sole box in ankle_roll frames.

    G1 sole spans x in [-0.054, +0.126] m, y in [-0.027, +0.027] m at z = -0.039 m.
    With defaults (front=5.0 cm, back=5.0 cm, side=2.5 cm, matching the 5 cm
    height-scanner resolution so worst-case nearest-cell rounding cannot mask
    edge proximity), the total checked footprint spans 28.0 cm x 10.4 cm —
    fitting cleanly centered inside a 30 cm stair tread while immediately
    penalizing toes within ~2.5 cm of a front riser or heels within ~2.5 cm of
    a drop-off edge. On flat ground and smooth slopes the foot-aligned ring
    stays coplanar with the surface (zero cost).
    """
    sole_z = -float(G1_SOLE_OFFSET)
    x_front = 0.126 + float(front_margin)
    x_back = -0.054 - float(back_margin)
    y_side = 0.027 + float(side_margin)
    ring = [
        (x_front, -0.022, sole_z),
        (x_front, 0.0, sole_z),
        (x_front, 0.022, sole_z),
        (x_back, -0.022, sole_z),
        (x_back, 0.0, sole_z),
        (x_back, 0.022, sole_z),
        (-0.030, -y_side, sole_z),
        (0.036, -y_side, sole_z),
        (0.100, -y_side, sole_z),
        (-0.030, y_side, sole_z),
        (0.036, y_side, sole_z),
        (0.100, y_side, sole_z),
    ]
    return torch.tensor([ring, ring], device=device, dtype=torch.float32)


def sole_world(pos, quat, offsets):
    points = offsets.expand(pos.shape[0], -1, -1, -1)
    return pos.unsqueeze(2) + quat_apply(
        quat.unsqueeze(2).expand(-1, -1, points.shape[2], -1), points
    )


def sample_grid(hits_z, xy, origin, resolution, nx, ny):
    """Nearest ray on the xy-ordered regular grid. Do not blur thin obstacles."""
    grid = (xy - origin) / resolution
    ix, iy = grid.round().long().unbind(-1)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    index = (iy * nx + ix).clamp(0, nx * ny - 1)
    heights = hits_z.gather(1, index.flatten(1)).view_as(ix)
    # A ray miss inside the map is a void. Outside the map, support is unknown.
    return heights, inside


def terrain_gaps(
    points,
    velocity,
    scanner,
    lookahead,
    lookahead_steps: int = 1,
    max_lookahead_dist: float | None = None,
):
    """Vertical clearance at each sample and a swept lookahead along foot velocity."""
    cfg, data = scanner.cfg.pattern_cfg, scanner.data
    nx = round(cfg.size[0] / cfg.resolution) + 1
    ny = round(cfg.size[1] / cfg.resolution) + 1
    if (
        cfg.ordering != "xy"
        or scanner.cfg.ray_alignment != "yaw"
        or nx * ny != data.ray_hits_w.shape[1]
    ):
        raise ValueError("G1 foot costs require the yaw-aligned xy height grid")
    # Rotate only the queried points into scanner coordinates. Grid origin
    # includes the forward offset. Work scales with feet, not rays x feet.
    max_dist = cfg.resolution if max_lookahead_dist is None else float(max_lookahead_dist)
    steps = 0 if (lookahead <= 0.0 or max_dist <= 0.0) else max(1, int(lookahead_steps))
    slices = [points]
    if steps > 0:
        delta = velocity[..., :2] * lookahead
        delta = delta / (delta.norm(dim=-1, keepdim=True) / max_dist).clamp_min(1)
        for step_idx in range(1, steps + 1):
            frac = float(step_idx) / float(steps)
            ahead = points.clone()
            ahead[..., :2] += (delta * frac).unsqueeze(2)
            slices.append(ahead)
    query = torch.cat(slices, dim=2) - data.pos_w[:, None, None, :]
    rotation = yaw_quat(data.quat_w)[:, None, None, :].expand(*query.shape[:-1], 4)
    xy = quat_apply_inverse(rotation, query)[..., :2]
    terrain, inside = sample_grid(
        data.ray_hits_w[..., 2],
        xy,
        scanner.ray_starts[0, 0, :2],
        cfg.resolution,
        nx,
        ny,
    )
    known = inside & torch.isfinite(terrain)
    n_pts = points.shape[2]
    terrain_known = torch.where(known, terrain, -torch.inf).view(
        points.shape[0], points.shape[1], steps + 1, n_pts
    )
    here = terrain_known[:, :, 0, :]
    swept_terrain = terrain_known.amax(dim=2)
    gap = points[..., 2] - here
    swept = points[..., 2] - swept_terrain
    inside_here = inside[:, :, :n_pts]
    return gap, swept, inside_here


def motion_cost(
    gap,
    swept,
    inside,
    air,
    stance,
    speed,
    margin,
    support_tol,
    stance_delay: float = 0.06,
):
    # Only the moving portion of a swing needs clearance. Ramp up after
    # lift-off and fade as the foot slows for landing. No extra credit above
    # the margin and no fixed world height or fixed swing period.
    minimum = swept.amin(dim=-1)
    travel = (speed / 0.8).clamp_max(1.5)
    lift = ((air - 0.02) / 0.04).clamp(0, 1)
    clearance = (1 - minimum / margin).clamp(0, 1.5).square() * lift * travel
    # A tilted sole on a matching slope is supported. A horizontal sole
    # overhanging an edge, a void or a narrow obstacle loses support.
    missing = ((gap.abs() - support_tol) / support_tol).clamp(0, 1)
    unsupported = (missing * inside).sum(dim=-1) / inside.sum(dim=-1).clamp_min(1)
    return clearance, unsupported * (stance > stance_delay)


class FootTerrainCost(ManagerTermBase):
    """Evaluate swing clearance, sole support, and foothold edge safety per foot."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.offsets = sole_offsets(env.device)
        self.edge_offsets = edge_ring_offsets(env.device)
        self.peak = torch.zeros(env.num_envs, 2, device=env.device)
        self.peaks = torch.zeros_like(self.peak)
        self.count = torch.zeros_like(self.peak)
        self.totals = torch.zeros(env.num_envs, 4, device=env.device)

    def __call__(
        self,
        env,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        terrain_cfg: SceneEntityCfg,
        command_name,
        margin,
        support_tol,
        lookahead,
        clearance_weight,
        support_weight,
        lookahead_steps: int = 1,
        max_lookahead_dist: float | None = None,
        edge_weight: float = 0.0,
        edge_tol: float = 0.030,
        stance_delay: float = 0.06,
    ):
        robot = env.scene[asset_cfg.name].data
        contact = env.scene.sensors[sensor_cfg.name]
        scanner = env.scene.sensors[terrain_cfg.name]
        ids = asset_cfg.body_ids
        pos = robot.body_pos_w[:, ids]
        quat = robot.body_quat_w[:, ids]
        velocity = robot.body_lin_vel_w[:, ids]
        points = sole_world(pos, quat, self.offsets)
        gap, swept, inside = terrain_gaps(
            points,
            velocity,
            scanner,
            lookahead,
            lookahead_steps=lookahead_steps,
            max_lookahead_dist=max_lookahead_dist,
        )
        air = contact.data.current_air_time[:, sensor_cfg.body_ids]
        stance = contact.data.current_contact_time[:, sensor_cfg.body_ids]
        speed = velocity[..., :2].norm(dim=-1)
        clearance, unsupported = motion_cost(
            gap,
            swept,
            inside,
            air,
            stance,
            speed,
            margin,
            support_tol,
            stance_delay=stance_delay,
        )
        if edge_weight > 0.0:
            edge_points = sole_world(pos, quat, self.edge_offsets)
            edge_gap, _, edge_inside = terrain_gaps(
                edge_points,
                velocity,
                scanner,
                0.0,
                lookahead_steps=1,
                max_lookahead_dist=0.0,
            )
            edge_missing = ((edge_gap.abs() - edge_tol) / edge_tol).clamp(0, 1)
            edge_unsafe = (
                (edge_missing * edge_inside).sum(dim=-1)
                / edge_inside.sum(dim=-1).clamp_min(1)
            ) * (stance > stance_delay)
            edge = edge_unsafe.sum(1)
        else:
            edge = torch.zeros(env.num_envs, device=env.device, dtype=pos.dtype)

        gate = movement_gate(env.command_manager.get_command(command_name))
        shortfall = clearance.sum(1) * gate
        support = unsupported.sum(1)

        # Peak height is a diagnostic only. Count complete swings separately
        # and exclude unknown terrain and large drops from the height metric.
        height = gap.amin(dim=-1)
        sample = (air > 0) & (height > 0) & (height < 0.6)
        self.peak = torch.where(sample, torch.maximum(self.peak, height), self.peak)
        landed = contact.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
        valid = (
            landed
            & (contact.data.last_air_time[:, sensor_cfg.body_ids] > 0.05)
            & (gate[:, None] > 0)
        )
        self.count += valid
        self.peaks += self.peak * valid
        self.peak.masked_fill_(stance > 0, 0.0)
        self.totals[:, 0] += 1
        self.totals[:, 1] += shortfall
        self.totals[:, 2] += support
        self.totals[:, 3] += edge
        return clearance_weight * shortfall + support_weight * support + edge_weight * edge

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        log = self._env.extras.setdefault("log", {})
        count = self.count[ids].sum(0)
        peaks = self.peaks[ids].sum(0)
        for i, side in enumerate(("left", "right")):
            log[f"Gait/peak_{side}_cm"] = 100 * peaks[i] / count[i].clamp_min(1)
        samples, shortfall, support, edge = self.totals[ids].sum(0)
        log["Gait/clearance_cost"] = shortfall / samples.clamp_min(1)
        log["Gait/support_cost"] = support / samples.clamp_min(1)
        log["Gait/edge_cost"] = edge / samples.clamp_min(1)
        for buffer in (self.peak, self.count, self.peaks, self.totals):
            buffer[ids] = 0


class StepCost(ManagerTermBase):
    """Charge once per touchdown, never give a bonus for extra contact events."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stats = torch.zeros(env.num_envs, 2, 4, device=env.device)
        self.moving_time = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        command_name,
        step_cost,
        timing_cost,
        air_window,
        contact_window,
    ):
        sensor = env.scene.sensors[sensor_cfg.name]
        ids = sensor_cfg.body_ids
        gate = movement_gate(env.command_manager.get_command(command_name))
        landed = sensor.compute_first_contact(env.step_dt)[:, ids]
        lifted = sensor.compute_first_air(env.step_dt)[:, ids]
        air = sensor.data.last_air_time[:, ids]
        stance = sensor.data.last_contact_time[:, ids]
        # Ignore initial spawn contact. Very short scuffs after real lift-off
        # still incur a cost, preventing the policy from farming rapid taps.
        landed = landed & (air > env.step_dt)
        lifted = lifted & (stance > env.step_dt)
        air_error = (1 - window_score(air, *air_window)) * landed
        stance_error = (1 - window_score(stance, *contact_window)) * lifted
        cost = step_cost * landed + timing_cost * (air_error + stance_error)
        self.moving_time += gate * env.step_dt
        self.stats[:, :, 0] += landed * gate[:, None]
        self.stats[:, :, 1] += air * landed * gate[:, None]
        self.stats[:, :, 2] += lifted * gate[:, None]
        self.stats[:, :, 3] += stance * lifted * gate[:, None]
        # RewardManager integrates over dt. These costs are per event.
        return gate * cost.sum(1) / env.step_dt

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        log = self._env.extras.setdefault("log", {})
        s = self.stats[ids].sum(0)
        for side, row in zip(("left", "right"), s):
            log[f"Gait/air_{side}_seconds"] = row[1] / row[0].clamp_min(1)
            log[f"Gait/contact_{side}_seconds"] = row[3] / row[2].clamp_min(1)
        log["Gait/steps_per_moving_second"] = s[:, 0].sum() / self.moving_time[
            ids
        ].sum().clamp_min(1.0e-6)
        self.stats[ids] = 0
        self.moving_time[ids] = 0
