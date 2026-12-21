"""Runtime wrapper for the imported Go2 terrain reconstructor on Unitree G1."""

from __future__ import annotations

from pathlib import Path

import torch

from ..networks import LidarTerrainReconstructor
from ..networks.lidar_terrain_reconstructor import spherical_ray_dirs
from .mid360 import Mid360ProjectorConfig, points_to_range_image
from .profiles import ReconstructorProfile, get_reconstructor_profile, rotate_ray_dirs_to_body
from .underfoot import UnderfootHistoryMap, footprint_mask_and_prediction


class Mid360TerrainReconstructor:
    """Load the Go2 checkpoint and run it with MID360 range data."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cuda",
        profile_name: str | None = None,
        profile: ReconstructorProfile | None = None,
        freeze: bool = True,
    ):
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"LiDAR reconstructor checkpoint not found: {checkpoint}")
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if profile is None and profile_name is not None:
            profile = get_reconstructor_profile(profile_name)
        if profile is None:
            profile = ReconstructorProfile(
                name=str(blob.get("profile", "mid360")),
                n_ch=int(blob["n_ch"]),
                n_az=int(blob["n_az"]),
                n_frames=int(blob["n_frames"]),
                proprio_dim=int(blob["proprio_dim"]),
                min_range=0.1,
                max_range=2.0,
                vertical_fov=(-45.0, 14.0),
                horizontal_fov=(-180.0, 180.0),
                gru_hidden_dim=int(blob.get("gru_hidden_dim", 256)),
                map_feat_dim=int(blob.get("map_feat_dim", 128)),
                style_ch=int(blob.get("style_ch", 32)),
                gru_delay_steps=int(blob["gru_delay_steps"]),
                use_hb_splat=bool(blob["use_hb_splat"]),
                use_height_splat=bool(blob["use_height_splat"]),
                hb_ny=int(blob.get("hb_ny", 17)),
                hb_nx=int(blob.get("hb_nx", 33)),
                hb_res=float(blob.get("hb_res", 0.05)),
                history_size_m=4.0,
            )
        self.profile = profile
        self.model = LidarTerrainReconstructor(
            n_ch=profile.n_ch,
            n_az=profile.n_az,
            n_frames=profile.n_frames,
            proprio_dim=profile.proprio_dim,
            max_range=profile.max_range,
            vfov=profile.vertical_fov,
            hfov=profile.horizontal_fov,
            map_feat_dim=profile.map_feat_dim,
            style_ch=profile.style_ch,
            gru_hidden_dim=profile.gru_hidden_dim,
            hb_ny=profile.hb_ny,
            hb_nx=profile.hb_nx,
            use_hb_splat=profile.use_hb_splat,
            use_height_splat=profile.use_height_splat,
            gru_delay_steps=profile.gru_delay_steps,
            hb_res=profile.hb_res,
        )
        source_state = blob.get("model_state_dict", blob)
        target_state = self.model.state_dict()
        compatible = {
            key: value
            for key, value in source_state.items()
            if key in target_state and tuple(target_state[key].shape) == tuple(value.shape)
        }
        skipped = [key for key in source_state if key not in compatible]
        self.model.load_state_dict(compatible, strict=False)
        # ``ray_dirs`` is a persistent buffer. Checkpoints written by wrapper
        # users may therefore contain either sensor-frame directions or the
        # once-rotated torso-frame directions. Rotating the latter a second
        # time corrupts the 3-D geometry while all tensor shapes still match.
        sensor_ray_dirs = spherical_ray_dirs(
            profile.n_ch,
            profile.n_az,
            vfov=profile.vertical_fov,
            hfov=profile.horizontal_fov,
        ).reshape(3, profile.n_ch, profile.n_az)
        body_ray_dirs = rotate_ray_dirs_to_body(sensor_ray_dirs, profile.mount_rpy)
        loaded_ray_dirs = source_state.get("ray_dirs")
        already_in_body_frame = False
        if loaded_ray_dirs is not None and tuple(loaded_ray_dirs.shape) == tuple(body_ray_dirs.shape):
            loaded_ray_dirs = loaded_ray_dirs.detach().cpu().float()
            already_in_body_frame = torch.allclose(
                loaded_ray_dirs, body_ray_dirs.float(), atol=1.0e-3, rtol=0.0
            )
        if not already_in_body_frame:
            self.model.ray_dirs.copy_(body_ray_dirs)
        self.pretrained_load_info = {
            "loaded": len(compatible),
            "skipped": skipped,
            "ray_dirs_already_in_body_frame": already_in_body_frame,
        }
        self.model.to(device).eval()
        if freeze:
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        self.device = torch.device(device)
        self.projector = Mid360ProjectorConfig(
            n_ch=self.model.n_ch,
            n_az=self.model.n_az,
            vertical_fov=profile.vertical_fov,
            horizontal_fov=profile.horizontal_fov,
            min_range=profile.min_range,
            max_range=profile.max_range,
        )
        self.underfoot_history = UnderfootHistoryMap(
            resolution=self.model.hb_res,
            size=profile.history_size_m,
            device=self.device,
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.model.reset_temporal_state(env_ids)
        self.underfoot_history.reset(env_ids)

    def infer_from_points(
        self,
        points_sensor: torch.Tensor,
        *,
        lidar_pos: torch.Tensor,
        lidar_quat: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor | None = None,
        origin_b: torch.Tensor | None = None,
        foot_xy_body: torch.Tensor | None = None,
        foot_height_body: torch.Tensor | None = None,
        foot_contact_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rng, mask = points_to_range_image(
            points_sensor,
            config=self.projector,
            ray_dirs=self.model.ray_dirs,
        )
        return self.infer_from_range_image(
            rng,
            mask,
            lidar_pos=lidar_pos,
            lidar_quat=lidar_quat,
            root_pos=root_pos,
            root_quat=root_quat,
            proprio=proprio,
            hidden=hidden,
            origin_b=origin_b,
            foot_xy_body=foot_xy_body,
            foot_height_body=foot_height_body,
            foot_contact_mask=foot_contact_mask,
        )

    def infer_from_range_image(
        self,
        rng: torch.Tensor,
        mask: torch.Tensor,
        *,
        lidar_pos: torch.Tensor,
        lidar_quat: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor | None = None,
        origin_b: torch.Tensor | None = None,
        foot_xy_body: torch.Tensor | None = None,
        foot_height_body: torch.Tensor | None = None,
        foot_contact_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rng = rng.to(self.device, dtype=torch.float32)
        mask = mask.to(self.device, dtype=torch.float32)
        proprio = proprio.to(self.device, dtype=torch.float32)
        with torch.no_grad():
            if self.model.use_height_splat:
                _, refined, hidden = self.model.forward_height_splat(
                    rng,
                    mask,
                    lidar_pos.to(self.device),
                    lidar_quat.to(self.device),
                    root_pos.to(self.device),
                    root_quat.to(self.device),
                    proprio,
                    hidden,
                    None if origin_b is None else origin_b.to(self.device),
                )
            else:
                _, refined, hidden = self.model(rng, mask, proprio, hidden)
            hit_mask = getattr(self.model, "_last_hit", None)
            if not self.model.use_height_splat:
                _, _, hit_mask, _ = self.model.splat_range_to_hb(
                    rng,
                    mask,
                    lidar_pos.to(self.device),
                    lidar_quat.to(self.device),
                    root_pos.to(self.device),
                    root_quat.to(self.device),
                )
                hit_mask = hit_mask.view(refined.shape[0], -1)
        if hit_mask is not None and foot_xy_body is not None and foot_height_body is not None:
            root_pos_device = root_pos.to(self.device)
            root_quat_device = root_quat.to(self.device)
            history_height, history_valid = self.underfoot_history.query_body_height(
                root_pos_device,
                root_quat_device,
                hb_x0=self.model.hb_x0,
                hb_y0=self.model.hb_y0,
                hb_nx=self.model.hb_nx,
                hb_ny=self.model.hb_ny,
            )
            footprint, prediction = footprint_mask_and_prediction(
                batch=refined.shape[0],
                hb_x0=self.model.hb_x0,
                hb_y0=self.model.hb_y0,
                hb_nx=self.model.hb_nx,
                hb_ny=self.model.hb_ny,
                resolution=self.model.hb_res,
                foot_xy_body=foot_xy_body,
                foot_height_body=foot_height_body,
                foot_contact_mask=foot_contact_mask,
                radius=0.20,
                device=self.device,
            )
            unseen = hit_mask <= 0.5
            fill = footprint & unseen
            refined = torch.where(fill, history_height, refined)
            refined = torch.where(fill & ~history_valid, prediction, refined)
            self.underfoot_history.update(
                refined,
                hit_mask,
                root_pos_device,
                root_quat_device,
                hb_x0=self.model.hb_x0,
                hb_y0=self.model.hb_y0,
                hb_nx=self.model.hb_nx,
                hb_ny=self.model.hb_ny,
            )
        return refined, hidden
