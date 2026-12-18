import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor


def illegal_feet_stumble(
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # 水平方向力 (X, Y)
    horizontal_force = torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids, :2], dim=-1).max(dim=1).values
    # 垂直方向力 (Z)
    vertical_force = torch.abs(net_contact_forces[:, :, sensor_cfg.body_ids, 2]).max(dim=1).values
    # 如果水平力比垂直力大 5 倍，则视为“绊倒”
    stumble_condition = horizontal_force > 10.0 * vertical_force
    # 判断每个环境中是否有任意一个脚部满足这个条件
    stumble = torch.any(stumble_condition, dim=-1)  # [num_envs], dtype: bool
    return stumble


def straight_up_top_height(levels: torch.Tensor) -> torch.Tensor:
    """Height of the landing after all 10 treads, in metres.

    Row 0 is flat. Later rows match ``straight_up_stairs._row_and_height``:
    4 cm on row 1 through 20 cm on the last row.
    """
    row = levels.to(dtype=torch.float)
    step = 0.04 + (row - 1.0).clamp(min=0.0) / 8.0 * (0.20 - 0.04)
    step = torch.where(levels <= 0, torch.zeros_like(step), step)
    return step * 10.0


def reached_forward_distance(
        env: ManagerBasedRLEnv,
        distance: float,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        min_above_top: float | None = None,
) -> torch.Tensor:
    """True once the flight is finished.

    ``distance`` is measured from the spawn along +x and is past the last
    riser. When ``min_above_top`` is set, the pelvis also has to be that far
    above the top landing, so crossing the line while still low does not count.
    """
    asset = env.scene[asset_cfg.name]
    root = asset.data.root_pos_w
    origin = env.scene.env_origins
    forward = root[:, 0] - origin[:, 0]
    done = forward >= float(distance)
    if min_above_top is not None:
        top = straight_up_top_height(env.scene.terrain.terrain_levels)
        done = done & (root[:, 2] - origin[:, 2] >= top + float(min_above_top))
    return done


def illegal_contact_out_of_time(
        env: ManagerBasedRLEnv,
        threshold: float,
        sensor_cfg: SceneEntityCfg,
        min_force: float = 0.0,
) -> torch.Tensor:
    """Bodies that have been in contact longer than ``threshold`` seconds.

    ``min_force`` filters out incidental touching. The contact sensor counts a
    body as in contact above 1 N, which on G1 also catches the two thigh links
    brushing past each other while walking: 2-10 N lasting well over 0.5 s, with
    the pelvis upright. Only a sustained contact that also reaches ``min_force``
    is treated as a real collision.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    sustained = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > threshold
    if min_force > 0.0:
        peak = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).amax(dim=1)
        sustained = sustained & (peak > min_force)
    return torch.any(sustained, dim=1)


def descent_stall(
        env: ManagerBasedRLEnv,
        min_forward: float,
        min_time: float,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """End an episode where a descent tile is not producing forward travel.

    Standing at the lip of a landing survives to the time limit and used to
    count as success. On a descent tile, after ``min_time`` seconds the pelvis
    has to be at least ``min_forward`` metres from the spawn, measured in the
    plane so a slightly diagonal descent still counts. Inverted pyramids, flat
    tiles, and the plate task spawn at or below their tile and are not
    affected.
    """
    if min_forward < 0.0 or min_time < 0.0:
        raise ValueError("min_forward and min_time must be non-negative.")
    asset: Articulation = env.scene[asset_cfg.name]
    origin = env.scene.env_origins
    on_descent = origin[:, 2] > 0.05
    delta_xy = asset.data.root_pos_w[:, :2] - origin[:, :2]
    travelled = torch.linalg.vector_norm(delta_xy, dim=1)
    elapsed = env.episode_length_buf.to(travelled.dtype) * float(env.step_dt)
    return on_descent & (travelled < float(min_forward)) & (elapsed > float(min_time))
