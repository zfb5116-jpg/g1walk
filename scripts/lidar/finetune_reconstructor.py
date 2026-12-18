"""Supervised fine-tuning for the G1 MID-360S terrain reconstructor.

The input file is a ``.pt`` or ``.npz`` tensor dataset with fields:
``range``, ``mask``, ``proprio``, ``lidar_pos``, ``lidar_quat``, ``root_pos``,
``root_quat`` and ``height_gt``. Optional fields are ``origin_b`` and ``hidden``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor"))

def load_tensors(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".npz":
        with np.load(path) as data:
            return {key: torch.as_tensor(data[key]) for key in data.files}
    return torch.load(path, map_location="cpu", weights_only=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--val-data", nargs="+", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default="mid360s")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--rough-weight", type=float, default=1.0)
    parser.add_argument("--refine-weight", type=float, default=1.0)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    from CtrlLab.tasks.manager_based.g1_task.perception.finetune import (
        configure_g1_mid360s_finetune,
        save_reconstructor_checkpoint,
    )
    from CtrlLab.tasks.manager_based.g1_task.perception.lidar_reconstructor import (
        Mid360TerrainReconstructor,
    )

    torch.manual_seed(args.seed)
    datasets = [load_tensors(path) for path in args.data]
    data = {}
    for key in datasets[0]:
        if all(key in dataset for dataset in datasets):
            data[key] = torch.cat([dataset[key] for dataset in datasets], dim=0)
    required = {
        "range", "mask", "proprio", "lidar_pos", "lidar_quat",
        "root_pos", "root_quat", "height_gt",
    }
    missing = required - data.keys()
    if missing:
        raise KeyError(f"Fine-tuning dataset is missing fields: {sorted(missing)}")
    count = int(data["range"].shape[0])
    val_data = None
    if args.val_data:
        val_sets = [load_tensors(path) for path in args.val_data]
        val_data = {
            key: torch.cat([dataset[key] for dataset in val_sets], dim=0)
            for key in required
        }

    reconstructor = Mid360TerrainReconstructor(
        args.init_checkpoint,
        device=args.device,
        profile_name=args.profile,
        freeze=False,
    )
    model = reconstructor.model.train()
    optimizer = configure_g1_mid360s_finetune(reconstructor, learning_rate=args.lr)
    print(
        f"[g1-mid360s-finetune] loaded {reconstructor.pretrained_load_info['loaded']} tensors, "
        f"skipped={reconstructor.pretrained_load_info['skipped']}, samples={count}",
        flush=True,
    )

    def evaluate_validation() -> dict[str, float] | None:
        if val_data is None:
            return None
        model.eval()
        sums = {"mse_rough": 0.0, "l1_rough": 0.0, "l1_refined": 0.0}
        total = int(val_data["range"].shape[0])
        with torch.no_grad():
            for start in range(0, total, max(1, int(args.batch_size))):
                end = min(total, start + max(1, int(args.batch_size)))
                batch = slice(start, end)
                rng = val_data["range"][batch].to(args.device).float()
                mask = val_data["mask"][batch].to(args.device).float()
                proprio = val_data["proprio"][batch].to(args.device).float()
                h_gt = val_data["height_gt"][batch].to(args.device).float()
                model.reset_temporal_state()
                if model.use_height_splat:
                    lidar_pos = val_data["lidar_pos"][batch].to(args.device).float()
                    lidar_quat = val_data["lidar_quat"][batch].to(args.device).float()
                    root_pos = val_data["root_pos"][batch].to(args.device).float()
                    root_quat = val_data["root_quat"][batch].to(args.device).float()
                    origin_b = val_data.get("origin_b")
                    origin_b = None if origin_b is None else origin_b[batch].to(args.device).float()
                    h_rough, h_refined, _ = model.forward_height_splat(
                        rng, mask, lidar_pos, lidar_quat, root_pos, root_quat, proprio, None, origin_b
                    )
                else:
                    h_rough, h_refined, _ = model(rng, mask, proprio, None)
                sums["mse_rough"] += float((h_rough - h_gt).square().mean()) * (end - start)
                sums["l1_rough"] += float((h_rough - h_gt).abs().mean()) * (end - start)
                sums["l1_refined"] += float((h_refined - h_gt).abs().mean()) * (end - start)
        model.train()
        return {key: value / total for key, value in sums.items()}

    before = evaluate_validation()
    if before is not None:
        print("[g1-mid360s-finetune] validation before: " + str(before), flush=True)

    for step in range(1, args.steps + 1):
        indices = torch.randint(0, count, (min(args.batch_size, count),))
        rng = data["range"][indices].to(args.device).float()
        mask = data["mask"][indices].to(args.device).float()
        proprio = data["proprio"][indices].to(args.device).float()
        lidar_pos = data["lidar_pos"][indices].to(args.device).float()
        lidar_quat = data["lidar_quat"][indices].to(args.device).float()
        root_pos = data["root_pos"][indices].to(args.device).float()
        root_quat = data["root_quat"][indices].to(args.device).float()
        height_gt = data["height_gt"][indices].to(args.device).float()
        origin_b = data.get("origin_b")
        if origin_b is not None:
            origin_b = origin_b[indices].to(args.device).float()
        hidden = data.get("hidden")
        if hidden is not None:
            hidden = hidden[indices].to(args.device).float()

        model.reset_temporal_state()
        if model.use_height_splat:
            h_rough, h_refined, hidden = model.forward_height_splat(
                rng,
                mask,
                lidar_pos,
                lidar_quat,
                root_pos,
                root_quat,
                proprio,
                hidden,
                origin_b,
            )
        else:
            h_rough, h_refined, hidden = model(rng, mask, proprio, hidden)
        loss, metrics = model.loss(
            h_rough,
            h_refined,
            height_gt,
            rough_weight=args.rough_weight,
            refine_weight=args.refine_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(
                f"step={step} loss={metrics['loss']:.5f} "
                f"l1_rough={metrics['l1_rough']:.5f} l1_refined={metrics['l1_plain']:.5f}",
                flush=True,
            )
        if args.save_every > 0 and step % args.save_every == 0:
            save_reconstructor_checkpoint(args.output, reconstructor, steps=step, extra={"lr": args.lr})

    save_reconstructor_checkpoint(
        args.output,
        reconstructor,
        steps=args.steps,
        extra={"lr": args.lr, "datasets": [str(path) for path in args.data]},
    )
    after = evaluate_validation()
    if after is not None:
        print("[g1-mid360s-finetune] validation after: " + str(after), flush=True)
    print(f"[g1-mid360s-finetune] saved {args.output}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
