"""Run a saved G1 policy without updating it and record a short rollout."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor"))

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--video", required=True)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--task", default="Unitree-G1-Velocity-Flat-CloseEye")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--allow_multi_env_video", action="store_true")
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--episode_length_s", type=float, default=30.0)
parser.add_argument("--fail_on_termination", action="store_true")
parser.add_argument("--upper_body_alpha", type=float, default=None)
parser.add_argument("--follow_camera", action="store_true")
parser.add_argument(
    "--fixed_cmd",
    type=float,
    nargs=3,
    default=None,
    metavar=("VX", "VY", "YAW"),
    help="Lock base_velocity command to a constant (vx, vy, yaw) and disable random heading/turning.",
)
parser.add_argument(
    "--terrain_preset",
    type=str,
    default=None,
    choices=[
        "stairs_up",
        "stairs_down",
        "stairs_up_16cm",
        "stairs_down_16cm",
        "boxes",
        "random_rough",
        "slope_up",
        "slope_down",
        "rat_guard",
    ],
    help="Override generator terrain with a single showcase terrain type.",
)
parser.add_argument(
    "--rat_guard_height",
    type=float,
    default=0.10,
    help="Rodent-guard plate height in meters when --terrain_preset=rat_guard (e.g. 0.02..0.20).",
)
parser.add_argument("--stats_json", type=Path, default=None)
parser.add_argument("--headless", action="store_true")
args, hydra_args = parser.parse_known_args()
if args.video and args.num_envs != 1 and not args.allow_multi_env_video:
    raise ValueError("Evaluation videos must contain exactly one G1; set --num_envs 1.")
if args.upper_body_alpha is not None and not 0.0 <= args.upper_body_alpha <= 1.0:
    raise ValueError("--upper_body_alpha must be in [0, 1].")
sys.argv = [sys.argv[0], *hydra_args]

from isaaclab.app import AppLauncher  # noqa: E402

app_parser = argparse.ArgumentParser(add_help=False)
AppLauncher.add_app_launcher_args(app_parser)
app_args, _ = app_parser.parse_known_args()
if args.headless:
    app_args.enable_cameras = True
app_launcher = AppLauncher(app_args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
import CtrlLab.tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab.utils.math import quat_apply, yaw_quat  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = "cuda:0"
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = args.episode_length_s
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.curriculum.upper_body_action.params["lock_waist"] = False
    env_cfg.curriculum.upper_body_action.params["open_after_steps"] = -1
    env_cfg.curriculum.upper_body_action.params["full_after_steps"] = 0
    if args.upper_body_alpha is not None:
        # The curriculum computes alpha=(step-open)/(full-open). At the first
        # evaluation step (step=0), placing `open` at -alpha*span and `full`
        # one span later yields the requested alpha exactly. The previous
        # `full=span` produced alpha/(1+alpha) instead.
        span = 1_000_000_000
        env_cfg.curriculum.upper_body_action.params["open_after_steps"] = -args.upper_body_alpha * span
        env_cfg.curriculum.upper_body_action.params["full_after_steps"] = (
            1.0 - args.upper_body_alpha
        ) * span
        # Evaluation must not inherit a resume-time curriculum step offset.
        os.environ["G1_UPPER_BODY_STEP_OFFSET"] = "0"
    if args.terrain_preset is not None:
        import isaaclab.terrains as terrain_gen
        from isaaclab.terrains import TerrainGeneratorCfg

        preset_map = {
            # Inverted pyramid spawns in the center valley -> walks UP stairs/slope outward.
            "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                step_height_range=(0.10, 0.10),
                step_width=0.30,
                platform_width=2.4,
                border_width=1.0,
                holes=False,
            ),
            # Pyramid spawns on the center platform -> walks DOWN stairs/slope outward.
            "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(
                step_height_range=(0.10, 0.10),
                step_width=0.30,
                platform_width=2.4,
                border_width=1.0,
                holes=False,
            ),
            "stairs_up_16cm": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                step_height_range=(0.16, 0.16),
                step_width=0.30,
                platform_width=2.4,
                border_width=1.0,
                holes=False,
            ),
            "stairs_down_16cm": terrain_gen.MeshPyramidStairsTerrainCfg(
                step_height_range=(0.16, 0.16),
                step_width=0.30,
                platform_width=2.4,
                border_width=1.0,
                holes=False,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                grid_width=0.45,
                grid_height_range=(0.06, 0.06),
                platform_width=1.5,
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                noise_range=(0.01, 0.06),
                noise_step=0.01,
                border_width=0.25,
            ),
            "slope_up": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                slope_range=(0.25, 0.25),
                platform_width=1.8,
                border_width=0.25,
            ),
            "slope_down": terrain_gen.HfPyramidSlopedTerrainCfg(
                slope_range=(0.25, 0.25),
                platform_width=1.8,
                border_width=0.25,
            ),
        }
        if args.terrain_preset == "rat_guard":
            from CtrlLab.tasks.manager_based.g1_task.config.terrain_cfg import (
                G1RatGuardStepOverTerrainCfg,
            )

            h = float(args.rat_guard_height)
            preset_map["rat_guard"] = G1RatGuardStepOverTerrainCfg(
                proportion=1.0,
                curriculum_num_rows=2,
                flat_first_row=False,
                height_range=(h, h),
            )
            tile_size = (10.0, 8.0)
            h_scale = 0.05
        else:
            tile_size = (12.0, 12.0)
            h_scale = 0.1
        env_cfg.scene.terrain.terrain_type = "generator"
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=tile_size,
            border_width=10.0,
            num_rows=1,
            num_cols=1,
            horizontal_scale=h_scale,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=False,
            sub_terrains={args.terrain_preset: preset_map[args.terrain_preset]},
        )
        env_cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.90)
    if args.fixed_cmd is not None:
        vx, vy, yaw = [float(x) for x in args.fixed_cmd]
        cmd_cfg = env_cfg.commands.base_velocity
        cmd_cfg.heading_command = False
        cmd_cfg.rel_standing_envs = 0.0
        cmd_cfg.rel_heading_envs = 0.0
        cmd_cfg.ranges.lin_vel_x = (vx, vx)
        cmd_cfg.ranges.lin_vel_y = (vy, vy)
        cmd_cfg.ranges.ang_vel_z = (yaw, yaw)
        cmd_cfg.limit_ranges.lin_vel_x = (vx, vx)
        cmd_cfg.limit_ranges.lin_vel_y = (vy, vy)
        cmd_cfg.limit_ranges.ang_vel_z = (yaw, yaw)
        if hasattr(env_cfg.events, "reset_base") and env_cfg.events.reset_base is not None:
            pose = dict(env_cfg.events.reset_base.params.get("pose_range", {}))
            pose["yaw"] = (0.0, 0.0)
            env_cfg.events.reset_base.params["pose_range"] = pose
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
    video_env = gym.wrappers.RecordVideo(
        env,
        video_folder=args.video,
        episode_trigger=lambda episode_id: True,
        video_length=args.steps,
        disable_logger=True,
    )
    if args.follow_camera:

        class FollowCamera(gym.Wrapper):
            """Keep the single G1 centered for the full evaluation video."""

            def _update_camera(self) -> None:
                raw_env = self.env.unwrapped
                root_pos = (
                    raw_env.scene["robot"].data.root_pos_w[0].detach().cpu().numpy()
                )
                eye = root_pos + np.array([2.8, -3.6, 2.05], dtype=np.float32)
                target = root_pos + np.array([0.30, 0.0, 0.48], dtype=np.float32)
                raw_env.sim.set_camera_view(eye=eye, target=target)

            def reset(self, **kwargs):
                result = self.env.reset(**kwargs)
                self._update_camera()
                return result

            def step(self, action):
                result = self.env.step(action)
                self._update_camera()
                return result

        video_env = FollowCamera(video_env)
    vec_env = RslRlVecEnvWrapper(video_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device="cuda:0")
    raw_env = video_env.unwrapped
    asset = raw_env.scene["robot"]
    contact_sensor = raw_env.scene.sensors["contact_forces"]
    foot_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    foot_body_ids = asset.find_bodies(foot_names, preserve_order=True)[0]
    sensor_names = list(contact_sensor.body_names)
    contact_ids = [sensor_names.index(name) for name in foot_names]
    try:
        step_params = raw_env.reward_manager.get_term_cfg("feet_step_length_tracking").params
    except (KeyError, ValueError):
        step_params = {}
    target_step_time = float(step_params.get("target_step_time", 0.45))
    min_target_step = float(step_params.get("min_step_length", 0.10))
    max_target_step = float(step_params.get("max_step_length", 0.40))
    n_env = int(raw_env.num_envs)
    last_touchdown_side = torch.full(
        (n_env,), -1, dtype=torch.long, device=raw_env.device
    )
    step_lengths = []
    target_step_lengths = []
    swing_clearances = []
    pelvis_heights = []
    forward_speeds = []
    yaw_errors = []
    terminations = 0
    all_touchdowns = 0
    raw_contact_on_events = 0
    debounced_contact_on_events = 0
    single_support_steps = 0
    double_support_steps = 0
    flight_steps = 0
    current_single_bout = torch.zeros(n_env, device=raw_env.device)
    completed_single_bouts = []
    obs, _ = vec_env.get_observations()
    with torch.inference_mode():
        for step in range(args.steps):
            actions = policy(obs)
            obs, _, dones, _ = vec_env.step(actions)
            done_mask = dones.bool()
            if bool(done_mask.any()):
                terminations += int(done_mask.sum())
                ended_bouts = current_single_bout[done_mask]
                if bool((ended_bouts > 0).any()):
                    completed_single_bouts.append(
                        (ended_bouts[ended_bouts > 0] * raw_env.step_dt).detach().cpu()
                    )
                current_single_bout[done_mask] = 0
                last_touchdown_side[done_mask] = -1
                print(
                    f"episode termination at step {step}: {int(done_mask.sum())} env(s)",
                    flush=True,
                )
                if args.fail_on_termination:
                    raise RuntimeError(f"evaluation terminated at step {step}")

            raw_env.update_debounced_contact_state()
            command = raw_env.command_manager.get_command("base_velocity")
            contact = raw_env.debounced_foot_contact
            touchdown = raw_env.debounced_touchdown
            raw_touchdown = (
                contact_sensor.compute_first_contact(raw_env.step_dt)[:, contact_ids] > 0.5
            )
            raw_contact_on_events += int(raw_touchdown.sum())
            debounced_contact_on_events += int(touchdown.sum())
            all_touchdowns += int(touchdown.any(dim=1).sum())
            single_touchdown = touchdown.sum(dim=1) == 1
            rows = torch.arange(n_env, device=raw_env.device)
            side = touchdown.to(dtype=torch.long).argmax(dim=1)
            other = 1 - side
            feet_xy = asset.data.body_pos_w[:, foot_body_ids, :2]
            forward = torch.zeros_like(asset.data.root_pos_w)
            forward[:, 0] = 1.0
            forward_xy = quat_apply(yaw_quat(asset.data.root_quat_w), forward)[:, :2]
            step_length = ((feet_xy[rows, side] - feet_xy[rows, other]) * forward_xy).sum(dim=1)
            target_length = torch.clamp(
                target_step_time * command[:, 0],
                min=min_target_step,
                max=max_target_step,
            )
            alternates = (last_touchdown_side >= 0) & (last_touchdown_side != side)
            valid_touchdown = (
                single_touchdown
                & alternates
                & contact[rows, other]
                & (step_length > 0.0)
                & (command[:, 0] > 0.05)
            )
            if bool(valid_touchdown.any()):
                step_lengths.append(step_length[valid_touchdown].detach().cpu())
                target_step_lengths.append(
                    target_length[valid_touchdown].detach().cpu()
                )
            if bool(single_touchdown.any()):
                last_touchdown_side[single_touchdown] = side[single_touchdown]

            single_stance = contact.sum(dim=1) == 1
            completed_bouts = (current_single_bout > 0) & ~single_stance
            if bool(completed_bouts.any()):
                completed_single_bouts.append(
                    (current_single_bout[completed_bouts] * raw_env.step_dt)
                    .detach()
                    .cpu()
                )
            current_single_bout = torch.where(
                single_stance,
                current_single_bout + 1.0,
                torch.zeros_like(current_single_bout),
            )
            support_count = contact.sum(dim=1)
            single_support_steps += int((support_count == 1).sum())
            double_support_steps += int((support_count == 2).sum())
            flight_steps += int((support_count == 0).sum())
            swing = ~contact
            sole_height = asset.data.body_pos_w[:, foot_body_ids, 2] - 0.039
            swing_height = (sole_height * swing.to(sole_height.dtype)).sum(dim=1)
            clearance_mask = single_stance & (command[:, 0] > 0.05)
            if bool(clearance_mask.any()):
                swing_clearances.append(swing_height[clearance_mask].detach().cpu())

            pelvis_heights.append(asset.data.root_pos_w[:, 2].mean().detach().cpu())
            root_lin_vel_b = getattr(asset.data, "root_lin_vel_b", None)
            if root_lin_vel_b is not None:
                forward_speeds.append(root_lin_vel_b[:, 0].mean().detach().cpu())
            yaw_errors.append(asset.data.heading_w.abs().mean().detach().cpu())

    def _summarize(parts: list[torch.Tensor]) -> dict[str, float | None]:
        if not parts:
            return {"mean": None, "std": None, "p95": None}
        values = torch.cat([part.reshape(-1) for part in parts]).float().numpy()
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "p95": float(np.percentile(values, 95)),
        }

    elapsed_s = float(args.steps * n_env * raw_env.step_dt)
    touchdown_count = int(sum(part.numel() for part in step_lengths))
    total_support_samples = max(1, int(args.steps * n_env))
    metrics = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "task": args.task,
        "num_envs": n_env,
        "control_steps": int(args.steps),
        "sim_duration_per_env_s": float(args.steps * raw_env.step_dt),
        "terminations": terminations,
        "step_length_m": _summarize(step_lengths),
        "target_step_length_m": _summarize(target_step_lengths),
        "swing_sole_clearance_m": _summarize(swing_clearances),
        "pelvis_height_m": _summarize(pelvis_heights),
        "forward_speed_mps": _summarize(forward_speeds),
        "absolute_yaw_rad": _summarize(yaw_errors),
        "step_cadence_hz": (
            float(all_touchdowns) / elapsed_s if elapsed_s > 0.0 else None
        ),
        "raw_contact_on_events": int(raw_contact_on_events),
        "debounced_contact_on_events": int(debounced_contact_on_events),
        "valid_landing_cadence_hz": (
            float(touchdown_count) / elapsed_s if elapsed_s > 0.0 else None
        ),
        "single_support_time_s": _summarize(completed_single_bouts),
        "single_support_ratio": float(single_support_steps) / total_support_samples,
        "double_support_ratio": float(double_support_steps) / total_support_samples,
        "flight_ratio": float(flight_steps) / total_support_samples,
    }
    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("[eval-metrics] " + json.dumps(metrics), flush=True)
    video_env.close()
    env.close()


main()
simulation_app.close()
