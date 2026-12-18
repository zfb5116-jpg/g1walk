"""Collect G1 MID-360S reconstruction samples from Isaac Lab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor"))

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=128)
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--terrain_level", type=int, default=None)
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# Hydra parses sys.argv when the task decorator is evaluated. Remove ordinary
# collection arguments after argparse has consumed them.
sys.argv = [sys.argv[0]]
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
from isaaclab.envs import mdp as lab_mdp  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import CtrlLab.tasks  # noqa: F401, E402
from CtrlLab.tasks.manager_based.g1_task.assets import G1_JOINT_NAMES, G1_LEG_JOINT_NAMES  # noqa: E402
from CtrlLab.tasks.manager_based.g1_task.lidar_hb_pattern import (  # noqa: E402
    YuHbLidarPatternCfg,
    yu_hb_lidar_keep_mask,
)
from CtrlLab.tasks.manager_based.g1_task.mdp.com import com_lin_vel_b  # noqa: E402
from CtrlLab.tasks.manager_based.g1_task.perception import get_reconstructor_profile  # noqa: E402


def _proprio(
    raw,
    actions: torch.Tensor,
    leg_joint_ids: torch.Tensor,
    leg_action_ids: torch.Tensor,
) -> torch.Tensor:
    robot = raw.scene["robot"]
    out = actions.new_zeros((raw.num_envs, 48))
    out[:, 0:3] = raw.command_manager.get_command("base_velocity")
    out[:, 3:6] = robot.data.root_ang_vel_b * 0.2
    gravity_w = out.new_zeros((raw.num_envs, 3))
    gravity_w[:, 2] = -1.0
    out[:, 6:9] = quat_apply_inverse(robot.data.root_quat_w, gravity_w)
    out[:, 9:21] = robot.data.joint_pos[:, leg_joint_ids] - robot.data.default_joint_pos[:, leg_joint_ids]
    out[:, 21:33] = robot.data.joint_vel[:, leg_joint_ids] * 0.05
    out[:, 33:45] = actions[:, leg_action_ids]
    out[:, 45:48] = com_lin_vel_b(robot)
    return out


def _range_image(raw, profile) -> tuple[torch.Tensor, torch.Tensor]:
    sensor = raw.scene.sensors["lidar"]
    ray_hits = sensor.data.ray_hits_w
    n_env, n_rays = ray_hits.shape[:2]
    sensor_pos = sensor.data.pos_w
    sensor_quat = sensor.data.quat_w
    quat = sensor_quat.unsqueeze(1).expand(-1, n_rays, -1).reshape(-1, 4)
    starts_local = sensor.ray_starts
    dirs_local = sensor.ray_directions
    if starts_local.ndim == 2:
        starts_local = starts_local.unsqueeze(0)
    if dirs_local.ndim == 2:
        dirs_local = dirs_local.unsqueeze(0)
    if starts_local.shape[0] == 1 and n_env > 1:
        starts_local = starts_local.expand(n_env, -1, -1)
    if dirs_local.shape[0] == 1 and n_env > 1:
        dirs_local = dirs_local.expand(n_env, -1, -1)
    starts = quat_apply(quat, starts_local.reshape(-1, 3)).view(n_env, n_rays, 3)
    starts += sensor_pos.unsqueeze(1)
    directions = quat_apply(quat, dirs_local.reshape(-1, 3)).view(n_env, n_rays, 3)
    ray_range = torch.linalg.norm(ray_hits - starts, dim=-1)
    inside = (ray_range >= profile.min_range) & (ray_range <= profile.max_range)
    mesh_ok = torch.isfinite(ray_hits).all(dim=-1) & (ray_hits[..., 2] > -2.0) & inside
    dz = directions[..., 2]
    plane_t = torch.where(dz < -1.0e-4, -starts[..., 2] / dz, torch.full_like(dz, float("inf")))
    plane_ok = (plane_t >= profile.min_range) & (plane_t <= profile.max_range)
    plane_hits = starts + directions * plane_t.unsqueeze(-1)
    hit_pos = torch.where(mesh_ok.unsqueeze(-1), ray_hits, plane_hits)
    valid = (mesh_ok | plane_ok) & torch.isfinite(hit_pos[..., 2])
    hit_range = torch.linalg.norm(hit_pos - starts, dim=-1)
    valid &= hit_range <= profile.max_range
    rng = torch.where(valid, hit_range, torch.zeros_like(hit_range))
    mask = valid.to(dtype=rng.dtype)
    pattern = sensor.cfg.pattern_cfg
    if isinstance(pattern, YuHbLidarPatternCfg):
        keep = yu_hb_lidar_keep_mask(pattern).to(device=rng.device)
        if int(keep.sum()) == n_rays:
            full_rng = rng.new_zeros(n_env, profile.n_ch * profile.n_az)
            full_mask = mask.new_zeros(n_env, profile.n_ch * profile.n_az)
            full_rng[:, keep] = rng
            full_mask[:, keep] = mask
            rng, mask = full_rng, full_mask
    return rng, mask


def _poses(raw):
    sensor = raw.scene.sensors["lidar"]
    robot = raw.scene["robot"]
    starts = sensor.ray_starts
    if starts.ndim == 3:
        origin_b = starts[:, 0, :]
    else:
        origin_b = starts[0:1, :].expand(raw.num_envs, -1)
    return (
        sensor.data.pos_w.clone(),
        sensor.data.quat_w.clone(),
        robot.data.root_pos_w.clone(),
        robot.data.root_quat_w.clone(),
        origin_b.clone(),
    )


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.seed = args.seed
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.policy.height_scanner = None
    if args.terrain_level is not None and env_cfg.scene.terrain is not None:
        env_cfg.scene.terrain.max_init_terrain_level = args.terrain_level
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    raw = env.unwrapped
    profile = get_reconstructor_profile("mid360s")
    robot = raw.scene["robot"]
    leg_joint_ids = torch.tensor(
        robot.find_joints(G1_LEG_JOINT_NAMES, preserve_order=True)[0],
        device=raw.device,
        dtype=torch.long,
    )
    leg_action_ids = torch.tensor(
        [G1_JOINT_NAMES.index(name) for name in G1_LEG_JOINT_NAMES],
        device=raw.device,
        dtype=torch.long,
    )
    total = int(args.num_envs * args.steps)
    data = {
        "range": torch.empty((total, profile.n_ch * profile.n_az), dtype=torch.float16),
        "mask": torch.empty((total, profile.n_ch * profile.n_az), dtype=torch.uint8),
        "proprio": torch.empty((total, profile.proprio_dim), dtype=torch.float16),
        "lidar_pos": torch.empty((total, 3), dtype=torch.float32),
        "lidar_quat": torch.empty((total, 4), dtype=torch.float32),
        "root_pos": torch.empty((total, 3), dtype=torch.float32),
        "root_quat": torch.empty((total, 4), dtype=torch.float32),
        "origin_b": torch.empty((total, 3), dtype=torch.float32),
        "height_gt": torch.empty((total, profile.hb_ny * profile.hb_nx), dtype=torch.float16),
    }
    obs, _ = env.reset(seed=args.seed)
    generator = torch.Generator(device=raw.device)
    generator.manual_seed(args.seed)
    for step in range(args.steps):
        phase = 2.0 * torch.pi * (step % 40) / 40.0
        actions = 0.04 * torch.randn(
            (args.num_envs, raw.action_space.shape[-1]),
            device=raw.device,
            generator=generator,
        )
        # Small alternating leg excitation keeps samples varied without forcing a fall.
        hip_l = G1_JOINT_NAMES.index("left_hip_pitch_joint")
        hip_r = G1_JOINT_NAMES.index("right_hip_pitch_joint")
        actions[:, hip_l] += 0.12 * torch.sin(torch.tensor(phase, device=raw.device))
        actions[:, hip_r] -= 0.12 * torch.sin(torch.tensor(phase, device=raw.device))
        obs, _, _, _, _ = env.step(actions)

        rng, mask = _range_image(raw, profile)
        proprio = _proprio(raw, actions, leg_joint_ids, leg_action_ids)
        lpos, lquat, rpos, rquat, origin_b = _poses(raw)
        critic = obs["critic"]
        height_gt = critic[:, -profile.hb_ny * profile.hb_nx :] / 0.2
        sl = slice(step * args.num_envs, (step + 1) * args.num_envs)
        data["range"][sl] = rng.detach().cpu().half()
        data["mask"][sl] = (mask.detach().cpu() > 0.5).to(torch.uint8)
        data["proprio"][sl] = proprio.detach().cpu().half()
        data["lidar_pos"][sl] = lpos.detach().cpu()
        data["lidar_quat"][sl] = lquat.detach().cpu()
        data["root_pos"][sl] = rpos.detach().cpu()
        data["root_quat"][sl] = rquat.detach().cpu()
        data["origin_b"][sl] = origin_b.detach().cpu()
        data["height_gt"][sl] = height_gt.detach().cpu().half()
        if step == 0 or (step + 1) % 32 == 0 or step + 1 == args.steps:
            print(
                f"[collect-mid360s] step={step + 1}/{args.steps} "
                f"valid_ratio={float(mask.mean()):.3f} "
                f"height_range=[{float(height_gt.min()):.3f},{float(height_gt.max()):.3f}]",
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output)
    print(f"[collect-mid360s] saved {args.output} samples={total}", flush=True)
    env.close()


main()
simulation_app.close()
