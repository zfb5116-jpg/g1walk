"""Evaluate a saved G1 policy on independent environments and report survival."""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor"))

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--task", default="Unitree-G1-Velocity-Flat-CloseEye")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--min-pass-rate", type=float, default=0.95)
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--episode_length_s", type=float, default=31.0)
parser.add_argument("--upper_body_open", action="store_true")
parser.add_argument("--upper_body_alpha", type=float, default=None)
parser.add_argument("--headless", action="store_true")
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0], *hydra_args]

from isaaclab.app import AppLauncher  # noqa: E402

app_parser = argparse.ArgumentParser(add_help=False)
AppLauncher.add_app_launcher_args(app_parser)
app_args, _ = app_parser.parse_known_args()
app_launcher = AppLauncher(app_args)
simulation_app = app_launcher.app
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
import CtrlLab.tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = "cuda:0"
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = args.episode_length_s
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.commands.base_velocity.debug_vis = False
    # Match the early-stage flat policy, where upper-body actions are still
    # mostly locked while the gait is being learned.
    env_cfg.curriculum.upper_body_action.params["lock_waist"] = False
    if args.upper_body_open:
        env_cfg.curriculum.upper_body_action.params["open_after_steps"] = -1
        env_cfg.curriculum.upper_body_action.params["full_after_steps"] = 0
    else:
        env_cfg.curriculum.upper_body_action.params["open_after_steps"] = 0
        env_cfg.curriculum.upper_body_action.params["full_after_steps"] = 1_000_000_000
    if args.upper_body_alpha is not None:
        span = 1_000_000_000
        env_cfg.curriculum.upper_body_action.params["open_after_steps"] = -args.upper_body_alpha * span
        env_cfg.curriculum.upper_body_action.params["full_after_steps"] = span
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = vec_env.get_observations()
    failed = torch.zeros(args.num_envs, dtype=torch.bool, device="cuda:0")
    termination_steps = []
    with torch.inference_mode():
        for step in range(args.steps):
            obs, _, dones, infos = vec_env.step(policy(obs))
            dones = dones.bool().to(failed.device)
            time_outs = infos.get("time_outs")
            time_outs = (
                torch.zeros_like(dones)
                if time_outs is None
                else time_outs.bool().to(failed.device)
            )
            first_failure = dones & ~time_outs & ~failed
            if first_failure.any():
                termination_steps.extend((step + 1 for _ in first_failure.nonzero()))
                failed |= first_failure

    passed_envs = int((~failed).sum())
    pass_rate = passed_envs / args.num_envs
    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "num_envs": args.num_envs,
        "steps": args.steps,
        "passed_envs": passed_envs,
        "failed_envs": args.num_envs - passed_envs,
        "pass_rate": pass_rate,
        "required_pass_rate": args.min_pass_rate,
        "passed": pass_rate >= args.min_pass_rate,
        "termination_steps": termination_steps,
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("VALIDATION_" + ("PASS" if result["passed"] else "FAIL") + " " + json.dumps(result), flush=True)
    vec_env.close()


main()
simulation_app.close()
