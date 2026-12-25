"""MID360 terrain reconstruction observations for the 29-DoF Unitree G1."""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ..assets import G1_FOOT_BODY_NAMES, G1_LEG_JOINT_NAMES, G1_SOLE_OFFSET
from ..lidar_hb_pattern import YuHbLidarPatternCfg, yu_hb_lidar_keep_mask
from ..perception import Mid360TerrainReconstructor
from .com import com_lin_vel_b


def reconstructed_mid360_height_scan(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    checkpoint: str,
    profile_name: str = "mid360",
) -> torch.Tensor:
    """Run the frozen Go2 reconstructor on MID360-style range data.

    Isaac Lab casts the checkpoint's 16×224 ray grid with the G1 MID360
    clipping volume. The real-robot path uses ``points_to_range_image`` from
    the perception package to produce the same grid from Livox XYZ points.
    """
    raw = env.unwrapped
    sensor = raw.scene.sensors[sensor_cfg.name]
    step = int(getattr(raw, "common_step_counter", -1))
    cache = getattr(raw, "_g1_lidar_recon_cache", None)
    if cache is not None and cache[0] == step:
        return cache[1]

    model = getattr(raw, "_g1_lidar_reconstructor", None)
    if model is None:
        model = Mid360TerrainReconstructor(checkpoint, device=raw.device, profile_name=profile_name)
        setattr(raw, "_g1_lidar_reconstructor", model)
        print(
            f"[g1-{profile_name}] loaded frozen reconstructor from {checkpoint}; "
            f"inherited={model.pretrained_load_info['loaded']}, "
            f"skipped={model.pretrained_load_info['skipped']}",
            flush=True,
        )

    ray_hits = sensor.data.ray_hits_w
    n_env, n_rays = ray_hits.shape[:2]
    sensor_pos = sensor.data.pos_w
    sensor_quat = sensor.data.quat_w
    quat = sensor_quat.unsqueeze(1).expand(-1, n_rays, -1).reshape(-1, 4)
    ray_start_local = sensor.ray_starts
    ray_dir_local = sensor.ray_directions
    if ray_start_local.ndim == 2:
        ray_start_local = ray_start_local.unsqueeze(0)
    if ray_dir_local.ndim == 2:
        ray_dir_local = ray_dir_local.unsqueeze(0)
    if ray_start_local.shape[0] == 1 and n_env > 1:
        ray_start_local = ray_start_local.expand(n_env, -1, -1)
    if ray_dir_local.shape[0] == 1 and n_env > 1:
        ray_dir_local = ray_dir_local.expand(n_env, -1, -1)

    starts = quat_apply(quat, ray_start_local.reshape(-1, 3)).view(n_env, n_rays, 3)
    starts += sensor_pos.unsqueeze(1)
    directions = quat_apply(quat, ray_dir_local.reshape(-1, 3)).view(n_env, n_rays, 3)
    ray_range = torch.linalg.norm(ray_hits - starts, dim=-1)
    robot: Articulation = raw.scene["robot"]

    terrain_types = getattr(raw.scene.terrain, "terrain_types", None)
    if terrain_types is not None:
        terrain_types = terrain_types.clone()
    root_position = robot.data.root_pos_w.clone()
    ray_cache = getattr(raw, "_g1_mid360_ray_cache", None)
    cache_hit = (
        ray_cache is not None
        and ray_cache[0] == step
        and (
            (ray_cache[1] is None and terrain_types is None)
            or (ray_cache[1] is not None and terrain_types is not None and torch.equal(ray_cache[1], terrain_types))
        )
        and torch.allclose(ray_cache[2], root_position)
    )
    if cache_hit:
        rng, mask = ray_cache[3], ray_cache[4]
    else:
        finite_hit = torch.isfinite(ray_hits).all(dim=-1)
        inside_range = (ray_range >= model.projector.min_range) & (ray_range <= model.projector.max_range)
        mesh_ok = finite_hit & (ray_hits[..., 2] > -5.0) & inside_range
        # Only fall back to the z=0 plane when no mesh was hit at all (never override
        # out-of-range hits on negative-Z stairs/slopes with a phantom z=0 ceiling).
        dz = directions[..., 2]
        plane_t = torch.where(
            (~finite_hit) & (dz < -1.0e-4),
            -starts[..., 2] / dz,
            torch.full_like(dz, float("inf")),
        )
        plane_ok = (plane_t >= model.projector.min_range) & (plane_t <= model.projector.max_range)
        plane_hits = starts + directions * plane_t.unsqueeze(-1)
        hit_pos = torch.where(mesh_ok.unsqueeze(-1), ray_hits, plane_hits)
        valid = mesh_ok | plane_ok
        hit_range = torch.linalg.norm(hit_pos - starts, dim=-1)
        valid &= torch.isfinite(hit_pos[..., 2]) & (hit_range >= model.projector.min_range) & (hit_range <= model.projector.max_range)
        rng = torch.where(valid, hit_range, torch.zeros_like(hit_range))
        mask = valid.to(dtype=rng.dtype)
        setattr(raw, "_g1_mid360_ray_cache", (step, terrain_types, root_position, rng, mask))

    pattern = sensor.cfg.pattern_cfg
    if isinstance(pattern, YuHbLidarPatternCfg):
        keep = yu_hb_lidar_keep_mask(pattern).to(device=rng.device)
        if int(keep.sum()) == n_rays:
            full_rng = rng.new_zeros(n_env, model.model.n_ch * model.model.n_az)
            full_mask = mask.new_zeros(n_env, model.model.n_ch * model.model.n_az)
            full_rng[:, keep] = rng
            full_mask[:, keep] = mask
            rng, mask = full_rng, full_mask

    episode_lengths = getattr(raw, "episode_length_buf", None)
    if episode_lengths is not None:
        reset_ids = torch.nonzero(episode_lengths == 0, as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            model.reset(reset_ids)

    proprio = rng.new_zeros((n_env, int(model.model.proprio_dim)))
    proprio[:, 0:3] = raw.command_manager.get_command("base_velocity")
    proprio[:, 3:6] = robot.data.root_ang_vel_b * 0.2
    gravity_w = rng.new_zeros((n_env, 3))
    gravity_w[:, 2] = -1.0
    proprio[:, 6:9] = quat_apply_inverse(robot.data.root_quat_w, gravity_w)
    leg_joint_ids = robot.find_joints(G1_LEG_JOINT_NAMES, preserve_order=True)[0]
    proprio[:, 9:21] = robot.data.joint_pos[:, leg_joint_ids] - robot.data.default_joint_pos[:, leg_joint_ids]
    proprio[:, 21:33] = robot.data.joint_vel[:, leg_joint_ids] * 0.05
    proprio[:, 33:45] = raw.action_manager.action[:, leg_joint_ids]
    if proprio.shape[-1] > 45:
        n_velocity = min(3, proprio.shape[-1] - 45)
        proprio[:, 45 : 45 + n_velocity] = com_lin_vel_b(robot)[:, :n_velocity]

    foot_ids = robot.find_bodies(G1_FOOT_BODY_NAMES, preserve_order=True)[0]
    n_feet = len(foot_ids)
    # Match height_scanner (attached to pelvis) and real-robot policy_runtime.py
    # (which uses pelvis world pose + pelvis-relative foot FK). Note that G1's
    # simplified URDF roots the articulation at torso_link (~5.4 cm above pelvis).
    pelvis_ids = getattr(raw, "_g1_pelvis_body_ids", None)
    if pelvis_ids is None:
        pelvis_ids = robot.find_bodies(["pelvis"], preserve_order=True)[0]
        setattr(raw, "_g1_pelvis_body_ids", pelvis_ids)
    if len(pelvis_ids) > 0:
        pelvis_idx = int(pelvis_ids[0])
        pelvis_pos_w = robot.data.body_pos_w[:, pelvis_idx]
        pelvis_quat_w = robot.data.body_quat_w[:, pelvis_idx]
    else:
        pelvis_pos_w = robot.data.root_pos_w
        pelvis_quat_w = robot.data.root_quat_w
    feet_relative_w = robot.data.body_pos_w[:, foot_ids] - pelvis_pos_w.unsqueeze(1)
    foot_xy_body = quat_apply_inverse(
        pelvis_quat_w.unsqueeze(1).expand(-1, n_feet, -1).reshape(-1, 4),
        feet_relative_w.reshape(-1, 3),
    ).view(n_env, n_feet, 3)
    foot_height_body = foot_xy_body[..., 2] - float(G1_SOLE_OFFSET)
    contact_mask = None
    contact_sensor = raw.scene.sensors.get("contact_forces")
    if contact_sensor is not None:
        foot_names = [robot.body_names[int(index)] for index in foot_ids]
        sensor_names = list(contact_sensor.body_names)
        if all(name in sensor_names for name in foot_names):
            sensor_ids = [sensor_names.index(name) for name in foot_names]
            contact_mask = contact_sensor.data.net_forces_w[:, sensor_ids].norm(dim=-1) > 1.0

    hidden = getattr(raw, "_g1_lidar_recon_hidden", None)
    height_map, hidden = model.infer_from_range_image(
        rng,
        mask,
        lidar_pos=sensor_pos,
        lidar_quat=sensor_quat,
        root_pos=pelvis_pos_w,
        root_quat=pelvis_quat_w,
        proprio=proprio,
        hidden=hidden,
        origin_b=ray_start_local[:, 0, :],
        foot_xy_body=foot_xy_body[..., :2],
        foot_height_body=foot_height_body,
        foot_contact_mask=contact_mask,
    )
    setattr(raw, "_g1_lidar_recon_hidden", hidden.detach())
    height_map = height_map.view(n_env, -1)
    setattr(raw, "_g1_lidar_recon_cache", (step, height_map))
    height_scanner = raw.scene.sensors.get("height_scanner")
    if height_scanner is not None:
        height_gt = (
            height_scanner.data.pos_w[:, 2:3]
            - height_scanner.data.ray_hits_w[..., 2]
            - 0.5
        ).clamp(-1.0, 1.0)
        setattr(
            raw,
            "_g1_visual_training_batch",
            {
                "range": rng.detach(),
                "mask": mask.detach(),
                "proprio": proprio.detach(),
                "lidar_pos": sensor_pos.detach(),
                "lidar_quat": sensor_quat.detach(),
                "root_pos": pelvis_pos_w.detach(),
                "root_quat": pelvis_quat_w.detach(),
                "origin_b": ray_start_local[:, 0, :].detach(),
                "height_gt": height_gt.detach(),
            },
        )
    return height_map
