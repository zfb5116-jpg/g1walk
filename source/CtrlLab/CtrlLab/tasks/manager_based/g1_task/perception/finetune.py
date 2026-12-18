"""Parameter selection and checkpoint saving for G1 MID-360S fine-tuning."""

from __future__ import annotations

from pathlib import Path

import torch

from .lidar_reconstructor import Mid360TerrainReconstructor


def configure_g1_mid360s_finetune(
    reconstructor: Mid360TerrainReconstructor,
    *,
    learning_rate: float = 3.0e-4,
    weight_decay: float = 1.0e-4,
) -> torch.optim.AdamW:
    """Unfreeze the branch used by G1 inference with differential learning rates."""
    model = reconstructor.model
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    groups: dict[float, list[torch.nn.Parameter]] = {}
    prefix_scale = {
        "proprio_encoder": 0.5,
        "height_enc": 1.0,
        "height_gru": 0.25,
        "height_gru_to_style": 0.5,
        "height_delta": 1.0,
        "refine": 1.0,
        "edge_clean": 1.0,
    }
    if not model.use_height_splat:
        prefix_scale = {
            "map_cnn": 0.25,
            "proprio_encoder": 0.5,
            "gru": 0.25,
            "gru_to_style": 0.5,
            "rough_head": 1.0,
            "refine": 1.0,
        }
    for name, parameter in model.named_parameters():
        scale = next((value for prefix, value in prefix_scale.items() if name.startswith(prefix)), None)
        if scale is None:
            continue
        parameter.requires_grad_(True)
        groups.setdefault(scale, []).append(parameter)
    if not groups:
        raise RuntimeError("No reconstructor parameters were selected for fine-tuning")
    return torch.optim.AdamW(
        [{"params": params, "lr": learning_rate * scale} for scale, params in groups.items()],
        weight_decay=weight_decay,
    )


def save_reconstructor_checkpoint(
    path: str | Path,
    reconstructor: Mid360TerrainReconstructor,
    *,
    steps: int,
    task: str = "g1-mid360s-finetune",
    extra: dict | None = None,
) -> None:
    profile = reconstructor.profile
    payload = {
        "model_state_dict": reconstructor.model.state_dict(),
        "ray_dirs_frame": "torso_link",
        "steps": int(steps),
        "task": task,
        "profile": profile.name,
        "n_ch": profile.n_ch,
        "n_az": profile.n_az,
        "n_frames": profile.n_frames,
        "proprio_dim": profile.proprio_dim,
        "gru_delay_steps": profile.gru_delay_steps,
        "gru_hidden_dim": profile.gru_hidden_dim,
        "map_feat_dim": profile.map_feat_dim,
        "style_ch": profile.style_ch,
        "max_range": profile.max_range,
        "vfov": profile.vertical_fov,
        "hfov": profile.horizontal_fov,
        "hb_ny": profile.hb_ny,
        "hb_nx": profile.hb_nx,
        "hb_res": profile.hb_res,
        "use_hb_splat": reconstructor.model.use_hb_splat,
        "use_height_splat": reconstructor.model.use_height_splat,
        "pretrained_load_info": reconstructor.pretrained_load_info,
    }
    if extra:
        payload.update(extra)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
