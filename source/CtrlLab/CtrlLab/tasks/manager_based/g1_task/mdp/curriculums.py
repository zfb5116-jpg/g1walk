import os
from typing import Sequence

import torch
from isaaclab.assets import Articulation

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

from .terminations import straight_up_top_height


def terrain_levels_lifetime(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        move_up_ratio: float = 0.98,
        move_down_ratio: float = 0.6,
        walk_distance_ratio: float = 0.5,
        forward_only: bool = False,
        platform_distance: float | None = None,
        min_above_top: float | None = None,
        hold_max_level: bool = False,
) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    # compute robot lifetime
    life_time = env.episode_length_buf[env_ids] / env.max_episode_length
    # Stairs use the planar distance. The rat-guard task counts only +x, toward
    # the plates, so walking off the side of a slab does not promote.
    delta_xy = asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    if forward_only:
        distance = delta_xy[:, 0]
    else:
        distance = torch.norm(delta_xy, dim=1)
    # Finishing the flight promotes. The pelvis must be past the last riser and,
    # when ``min_above_top`` is set, standing on that landing rather than
    # crossing the line while still low.
    if platform_distance is not None:
        on_platform = distance >= float(platform_distance)
        if min_above_top is not None:
            top = straight_up_top_height(terrain.terrain_levels[env_ids])
            pelvis = asset.data.root_pos_w[env_ids, 2] - env.scene.env_origins[env_ids, 2]
            on_platform = on_platform & (pelvis >= top + float(min_above_top))
        life_time = torch.where(on_platform, torch.ones_like(life_time), life_time)
        move_up_walk = on_platform
    else:
        move_up_walk = distance > terrain.cfg.terrain_generator.size[0] * walk_distance_ratio
    move_up_lifetime = life_time > move_up_ratio
    # robots that walked far enough progress to harder terrains
    move_up = move_up_lifetime & move_up_walk
    # robots that walked less than half of their required distance go to simpler terrains
    move_down = life_time < move_down_ratio
    move_down *= ~move_up
    # The stock update sends a solved last row to a random row. Hold that row.
    if hold_max_level:
        at_max = terrain.terrain_levels[env_ids] >= terrain.max_terrain_level - 1
        move_up = move_up & ~at_max
        move_down = move_down & ~at_max
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())


def lin_vel_cmd_levels(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        reward_term_name: str = "tracking_lin_vel_x",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def flat_speed_step_curriculum(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        initial_min: float = 0.2,
        initial_max: float = 0.5,
        middle_min: float = 0.3,
        middle_max: float = 0.8,
        final_min: float = 0.3,
        final_max: float = 1.0,
        total_iterations: int = 5000,
        steps_per_iteration: int = 24,
) -> torch.Tensor:
    """Advance the V3 flat speed box in three stages.

    The step-length target is computed from the forward speed command, so
    moving the command box from 0.2→0.5 to 0.3→0.8 and finally 0.3→1.0
    simultaneously expands the commanded stride target.
    """
    del env_ids
    if not 0.0 <= initial_min < initial_max <= middle_max <= final_max:
        raise ValueError("speed curriculum bounds must be ordered and non-negative")
    if middle_min >= middle_max or final_min >= final_max:
        raise ValueError("each speed stage must have min < max")
    if total_iterations <= 0 or steps_per_iteration <= 0:
        raise ValueError("curriculum duration must be positive")

    step_offset = int(os.environ.get("G1_V3_CURRICULUM_STEP_OFFSET", "0"))
    progress = float(int(env.common_step_counter) + step_offset) / float(
        int(total_iterations) * int(steps_per_iteration)
    )
    if progress < 1.0 / 3.0:
        low, high = initial_min, initial_max
    elif progress < 2.0 / 3.0:
        low, high = middle_min, middle_max
    else:
        low, high = final_min, final_max

    command_cfg = env.command_manager.get_term("base_velocity").cfg
    command_cfg.ranges.lin_vel_x = (float(low), float(high))
    # These flat-running commands stay pinned throughout the curriculum.
    command_cfg.ranges.lin_vel_y = (0.0, 0.0)
    command_cfg.ranges.ang_vel_z = (0.0, 0.0)
    command_cfg.ranges.heading = (0.0, 0.0)
    return torch.tensor(float(high), device=env.device)


def flat_v4_curriculum(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        steps_per_iteration: int = 24,
        phase1_iterations: int = 400,
        phase2_iterations: int = 1000,
) -> torch.Tensor:
    """Three-stage V4 transition from the stable 3 Hz walk to long strides.

    The run starts from V3 Strong iteration 1600. Local stage one lasts 400
    iterations (to ~2000), stage two 1000 iterations (to ~3000), and stage
    three supplies the final long-cycle configuration through iteration 5000.
    Setting ``G1_V4_LOCAL_STEP_OFFSET`` preserves the stage after a restart.
    """
    del env_ids
    if steps_per_iteration <= 0 or phase1_iterations <= 0 or phase2_iterations <= 0:
        raise ValueError("V4 curriculum durations must be positive")
    local_step = int(env.common_step_counter) + int(
        os.environ.get("G1_V4_LOCAL_STEP_OFFSET", "0")
    )
    local_iteration = float(local_step) / float(steps_per_iteration)
    if local_iteration < phase1_iterations:
        stage = 1
    elif local_iteration < phase1_iterations + phase2_iterations:
        stage = 2
    else:
        stage = 3

    stages = {
        1: {
            "speed": (0.2, 0.5),
            "step_weight": 35.0,
            "target_step_time": 0.60,
            "min_step": 0.15,
            "max_step": 0.25,
            "step_std": 0.12,
            "single_weight": 4.0,
            "single_target": 0.45,
            "swing_weight": 6.0,
            "air": (0.20, 0.45, 0.65, 0.90),
            "frequency_weight": 2.0,
            "frequency_std": 0.80,
            "gait_weight": 0.0,
            "short_weight": -5.0,
            "short_min": 0.15,
            "cycle": (1.0, 1.2),
        },
        2: {
            "speed": (0.3, 0.6),
            "step_weight": 40.0,
            "target_step_time": 0.70,
            "min_step": 0.25,
            "max_step": 0.35,
            "step_std": 0.135,
            "single_weight": 6.0,
            "single_target": 0.55,
            "swing_weight": 8.0,
            "air": (0.225, 0.50, 0.72, 1.00),
            "frequency_weight": 3.0,
            "frequency_std": 0.60,
            "gait_weight": 1.0,
            "short_weight": -10.0,
            "short_min": 0.20,
            "cycle": (1.2, 1.6),
        },
        3: {
            "speed": (0.4, 0.75),
            "step_weight": 50.0,
            "target_step_time": 0.80,
            "min_step": 0.30,
            "max_step": 0.50,
            "step_std": 0.15,
            "single_weight": 8.0,
            "single_target": 0.70,
            "swing_weight": 10.0,
            "air": (0.25, 0.55, 0.80, 1.10),
            "frequency_weight": 4.0,
            "frequency_std": 0.40,
            "gait_weight": 2.0,
            "short_weight": -20.0,
            "short_min": 0.25,
            "cycle": (1.33, 2.0),
        },
    }
    cfg_stage = stages[stage]
    command_cfg = env.command_manager.get_term("base_velocity").cfg
    command_cfg.ranges.lin_vel_x = cfg_stage["speed"]
    command_cfg.ranges.lin_vel_y = (0.0, 0.0)
    command_cfg.ranges.ang_vel_z = (0.0, 0.0)
    command_cfg.ranges.heading = (0.0, 0.0)

    # Mutating term params is only needed when the stage changes. The gait
    # phase-locked term runs even at weight 0 so its clock is synchronized
    # before the stage-two weight is enabled.
    if getattr(env, "_g1_v4_stage", None) != stage:
        reward_manager = env.reward_manager
        step_term = reward_manager.get_term_cfg("feet_step_length_tracking")
        step_term.weight = cfg_stage["step_weight"]
        step_term.params.update(
            {
                "target_step_time": cfg_stage["target_step_time"],
                "min_step_length": cfg_stage["min_step"],
                "max_step_length": cfg_stage["max_step"],
                "std": cfg_stage["step_std"],
            }
        )
        single_term = reward_manager.get_term_cfg("feet_single_stance")
        single_term.weight = cfg_stage["single_weight"]
        single_term.params["target_time"] = cfg_stage["single_target"]
        swing_term = reward_manager.get_term_cfg("feet_swing_time")
        swing_term.weight = cfg_stage["swing_weight"]
        air_zero_min, air_full_min, air_full_max, air_zero_max = cfg_stage["air"]
        swing_term.params.update(
            {
                "air_zero_min": air_zero_min,
                "air_full_min": air_full_min,
                "air_full_max": air_full_max,
                "air_zero_max": air_zero_max,
                "min_progress": 0.0,
            }
        )
        frequency_term = reward_manager.get_term_cfg("feet_step_frequency_tracking")
        frequency_term.weight = cfg_stage["frequency_weight"]
        frequency_term.params.update(
            {
                "target_step_time": cfg_stage["target_step_time"],
                "min_step_length": cfg_stage["min_step"],
                "max_step_length": cfg_stage["max_step"],
                "frequency_std": cfg_stage["frequency_std"],
            }
        )
        short_term = reward_manager.get_term_cfg("feet_short_step_penalty")
        short_term.weight = cfg_stage["short_weight"]
        short_term.params["min_step_length"] = cfg_stage["short_min"]
        gait_term = reward_manager.get_term_cfg("feet_gait")
        gait_term.weight = cfg_stage["gait_weight"]
        gait_term.params.update(
            {
                "target_step_time": cfg_stage["target_step_time"],
                "min_step_length": cfg_stage["min_step"],
                "max_step_length": cfg_stage["max_step"],
                "cycle_time_min": cfg_stage["cycle"][0],
                "cycle_time_max": cfg_stage["cycle"][1],
            }
        )
        clearance_term = reward_manager.get_term_cfg("feet_clearance")
        clearance_term.params.update(
            {
                "dynamic_cycle_time": True,
                "target_step_time": cfg_stage["target_step_time"],
                "min_step_length": cfg_stage["min_step"],
                "max_step_length": cfg_stage["max_step"],
                "stance_ratio": 0.60,
                "cycle_time_min": cfg_stage["cycle"][0],
                "cycle_time_max": cfg_stage["cycle"][1],
            }
        )
        env._g1_v4_stage = stage

    return torch.tensor(float(cfg_stage["speed"][1]), device=env.device)


def flat_v4_1_balance_curriculum(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        steps_per_iteration: int = 24,
        phase1_iterations: int = 400,
        phase2_iterations: int = 1000,
) -> torch.Tensor:
    """V4 schedule with V4.1 left/right balance constraints kept active."""
    speed = flat_v4_curriculum(
        env,
        env_ids,
        steps_per_iteration=steps_per_iteration,
        phase1_iterations=phase1_iterations,
        phase2_iterations=phase2_iterations,
    )
    rewards = env.reward_manager

    def stronger_positive(name: str, minimum: float) -> None:
        term = rewards.get_term_cfg(name)
        term.weight = max(float(term.weight), float(minimum))

    def stronger_penalty(name: str, maximum: float) -> None:
        term = rewards.get_term_cfg(name)
        term.weight = min(float(term.weight), float(maximum))

    stronger_positive("feet_step_length_tracking", 40.0)
    stronger_positive("feet_single_stance", 4.0)
    stronger_positive("feet_swing_time", 8.0)
    # Gait was synchronized silently in V4 stage one. V4.1 enables it at once
    # now that the phase-state dtype bug has been fixed and smoke-tested.
    stronger_positive("feet_gait", 1.0)
    stronger_penalty("feet_step_length_balance", -3.0)
    stronger_penalty("feet_air_time_balance", -1.5)
    stronger_penalty("feet_air_time_variance", -0.5)
    stronger_penalty("feet_slide", -2.0)
    stronger_penalty("feet_slip", -0.5)
    rewards.get_term_cfg("feet_air_time_balance").params["max_air_time"] = 1.10
    return speed


def flat_v42_curriculum(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        steps_per_iteration: int = 24,
        phase1_iterations: int = 400,
        phase2_iterations: int = 1000,
) -> torch.Tensor:
    """V4.2 unified debounced-contact, low-cadence curriculum.

    Stage targets follow V4. The default mirrors V4.2 "initial" weights;
    setting ``G1_V42_USE_FINAL_WEIGHTS=1`` switches the soft weights to the
    final table without changing the validated contact/time functions.
    """
    speed = flat_v4_curriculum(
        env,
        env_ids,
        steps_per_iteration=steps_per_iteration,
        phase1_iterations=phase1_iterations,
        phase2_iterations=phase2_iterations,
    )
    final_weights = os.environ.get("G1_V42_USE_FINAL_WEIGHTS", "0") == "1"
    rewards = env.reward_manager
    step_cfg = rewards.get_term_cfg("feet_step_length_tracking")
    target_step_time = float(step_cfg.params["target_step_time"])
    min_step = float(step_cfg.params["min_step_length"])
    max_step = float(step_cfg.params["max_step_length"])
    gait_cfg = rewards.get_term_cfg("feet_gait")
    cycle_min = float(gait_cfg.params["cycle_time_min"])
    cycle_max = float(gait_cfg.params["cycle_time_max"])
    stage = int(getattr(env, "_g1_v4_stage", 3))
    short_min = {1: 0.15, 2: 0.20, 3: 0.25}[stage]

    step_cfg.weight = 50.0
    step_cfg.params["use_debounced_contact"] = True

    swing_cfg = rewards.get_term_cfg("feet_swing_time")
    swing_cfg.weight = 10.0
    swing_cfg.params.update(
        {
            "air_zero_min": 0.0,
            "air_full_min": 0.55,
            "air_full_max": 0.75,
            "air_zero_max": 1.0,
            "min_progress": 0.0,
        }
    )

    single_cfg = rewards.get_term_cfg("feet_single_stance")
    single_cfg.weight = 8.0 if final_weights else 6.0
    clearance_cfg = rewards.get_term_cfg("feet_clearance")
    clearance_cfg.weight = 5.0 if final_weights else 4.0

    frequency_cfg = rewards.get_term_cfg("feet_step_frequency_tracking")
    frequency_cfg.weight = 4.0 if final_weights else 2.0
    frequency_cfg.params.update(
        {
            "target_step_time": target_step_time,
            "min_step_length": min_step,
            "max_step_length": max_step,
            "use_debounced_contact": True,
        }
    )

    high_cfg = rewards.get_term_cfg("feet_high_frequency_penalty")
    high_cfg.weight = -4.0 if final_weights else -2.0
    high_cfg.params.update(
        {
            "target_step_time": target_step_time,
            "min_step_length": min_step,
            "max_step_length": max_step,
            "frequency_ema_time": 1.0,
            "command_threshold": 0.10,
        }
    )

    gait_cfg.weight = 2.0 if final_weights else 0.5
    gait_cfg.params.update(
        {
            "offset": (0.0, 0.5),
            "stance_ratio": 0.60,
            "sync_gain": 0.05,
            "max_correction": 0.02,
        }
    )

    short_cfg = rewards.get_term_cfg("feet_short_step_penalty")
    short_cfg.weight = -20.0 if final_weights else -10.0
    short_cfg.params.update(
        {
            "min_step_length": short_min,
            "use_debounced_contact": True,
            "require_alternation": False,
            "require_other_support": False,
        }
    )

    forward_cfg = rewards.get_term_cfg("feet_swing_forward_tracking")
    forward_cfg.weight = 6.0 if final_weights else 4.0
    forward_cfg.params.update(
        {
            "target_step_time": target_step_time,
            "min_step_length": min_step,
            "max_step_length": max_step,
            "stance_ratio": 0.60,
            "cycle_time_min": cycle_min,
            "cycle_time_max": cycle_max,
            "position_std": 0.12,
            "command_threshold": 0.10,
        }
    )

    overdue_cfg = rewards.get_term_cfg("feet_overdue_penalty")
    overdue_cfg.weight = -3.0 if final_weights else -2.0
    overdue_cfg.params.update(
        {"max_step_interval": 1.25, "command_threshold": 0.10}
    )

    rewards.get_term_cfg("feet_alternating").weight = 0.5
    rewards.get_term_cfg("feet_alternating").params["use_debounced_contact"] = True
    nofly_cfg = rewards.get_term_cfg("feet_no_fly")
    nofly_cfg.weight = 1.0
    nofly_cfg.params.update({"max_air_time": 1.10, "use_debounced_contact": True})
    balance_cfg = rewards.get_term_cfg("feet_step_length_balance")
    balance_cfg.weight = -3.0
    balance_cfg.params["use_debounced_contact"] = True
    rewards.get_term_cfg("feet_air_time_balance").weight = -1.5
    rewards.get_term_cfg("feet_air_time_balance").params["max_air_time"] = 1.10
    rewards.get_term_cfg("feet_air_time_variance").weight = -0.5
    rewards.get_term_cfg("feet_slide").weight = -2.0
    rewards.get_term_cfg("feet_slip").weight = -0.5
    return speed


def ang_vel_cmd_levels(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        reward_term_name: str = "heading_tracking",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)


def upper_body_action_curriculum(
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        first_joint: int = 12,
        open_after_steps: int = 0,
        full_after_steps: int = 48000,
        lock_waist: bool = False,
) -> torch.Tensor:
    """Open arm position targets from zero to their nominal scale.

    ``full_after_steps`` of 48000 is 2000 PPO iterations at 24 steps per iteration.
    The legs stay at the nominal scale the whole time. With ``lock_waist`` the
    three waist joints stay at scale 0, so the policy cannot bend the torso.
    """
    del env_ids
    term = env.action_manager.get_term("JointPositionAction")
    if isinstance(term._scale, (float, int)):
        term._scale = torch.full(
            (env.num_envs, term.action_dim), float(term._scale), device=env.device
        )
    if not hasattr(term, "_upper_body_full_scale"):
        term._upper_body_full_scale = term._scale[:, first_joint:].detach().clone()
    # A resumed process starts its local step counter at zero. The optional
    # offset restores the curriculum position represented by the checkpoint
    # instead of abruptly locking the upper body again.
    step = int(env.common_step_counter) + int(
        os.environ.get("G1_UPPER_BODY_STEP_OFFSET", "0")
    )
    span = max(int(full_after_steps) - int(open_after_steps), 1)
    alpha = min(max(step - int(open_after_steps), 0) / span, 1.0)
    term._scale[:, first_joint:] = term._upper_body_full_scale * alpha
    if lock_waist:
        waist_ids = [i for i, name in enumerate(term._joint_names) if str(name).startswith("waist_")]
        if waist_ids:
            term._scale[:, waist_ids] = 0.0
    return torch.tensor(alpha, device=env.device)
