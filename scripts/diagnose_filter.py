import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.config import load_yaml
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.runtime.devices import observe_gpus, select_device
from ais_rvae.runtime.runner import collate_model_batch
from ais_rvae.runtime.trainer import _move_batch


def _subset(dataset: WindowDataset, count: int, seed: int) -> Subset:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def _trajectory_errors(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    distance = torch.linalg.vector_norm(prediction - target, dim=-1)
    ade = (distance * mask).sum(dim=1) / mask.sum(dim=1)
    horizon = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, horizon[None], -1).max(dim=1).values
    rows = torch.arange(mask.shape[0], device=mask.device)
    return ade, distance[rows, last]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True, choices=(0, 1))
    parser.add_argument("--windows", type=int, default=4096)
    parser.add_argument("--acceleration-multiplier", type=float, default=1.0)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/windows_60x30_v1.pt"))
    args = parser.parse_args()
    manifest = load_yaml(Path("research/manifests/experiment_v1.yaml"))
    process = json.loads(Path("research/manifests/process_noise_v1.json").read_text())
    config = ModelConfig(
        history_dim=128,
        latent_dim=16,
        horizon=30,
        filter_hidden_size=64,
        acceleration_scale=(
            process["isotropic_scale_m_per_s2"] * args.acceleration_multiplier
        ),
    )
    model = build_model("ais_rvae", config)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.quality_filter.acceleration_scale.fill_(config.acceleration_scale)
    device_index = select_device(observe_gpus(), (args.device,))
    device = torch.device(f"cuda:{device_index}")
    model.to(device).eval()
    dataset = _subset(
        WindowDataset(args.cache, split=2),
        args.windows,
        manifest["data"]["selection_seed"] + 2,
    )
    loader = DataLoader(
        dataset,
        batch_size=manifest["training"]["batch_size"],
        shuffle=False,
        num_workers=manifest["training"]["workers"],
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_model_batch,
    )
    values = {
        key: []
        for key in (
            "position_shift",
            "velocity_shift",
            "raw_cv_ade",
            "raw_cv_fde",
            "filtered_cv_ade",
            "filtered_cv_fde",
            "state_trace",
            "covariance_abs_max",
            "representation_abs_mean",
            "representation_saturated_fraction",
            "responsibilities",
        )
    }
    with torch.no_grad():
        for batch in loader:
            moved = _move_batch(batch, device)
            filtered = model._filter(moved)
            raw_state = moved.observations[:, -1]
            filtered_state = filtered.means[:, -1]
            offsets = moved.query_offsets
            raw_prediction = raw_state[:, None, :2] + offsets[..., None] * raw_state[:, None, 2:]
            filtered_prediction = (
                filtered_state[:, None, :2]
                + offsets[..., None] * filtered_state[:, None, 2:]
            )
            raw_ade, raw_fde = _trajectory_errors(
                raw_prediction, moved.targets, moved.target_mask
            )
            filtered_ade, filtered_fde = _trajectory_errors(
                filtered_prediction, moved.targets, moved.target_mask
            )
            covariance = filtered.covariances[:, -1]
            representation = model.motion.encode_history(filtered)
            values["position_shift"].append(
                torch.linalg.vector_norm(filtered_state[:, :2] - raw_state[:, :2], dim=-1).cpu()
            )
            values["velocity_shift"].append(
                torch.linalg.vector_norm(filtered_state[:, 2:] - raw_state[:, 2:], dim=-1).cpu()
            )
            values["raw_cv_ade"].append(raw_ade.cpu())
            values["raw_cv_fde"].append(raw_fde.cpu())
            values["filtered_cv_ade"].append(filtered_ade.cpu())
            values["filtered_cv_fde"].append(filtered_fde.cpu())
            values["state_trace"].append(
                torch.diagonal(covariance, dim1=-2, dim2=-1).sum(dim=-1).cpu()
            )
            values["covariance_abs_max"].append(covariance.abs().amax(dim=(1, 2)).cpu())
            values["representation_abs_mean"].append(representation.abs().mean(dim=-1).cpu())
            values["representation_saturated_fraction"].append(
                (representation.abs() > 0.99).to(torch.float32).mean(dim=-1).cpu()
            )
            values["responsibilities"].append(filtered.responsibilities[:, -1].cpu())
    tensors = {key: torch.cat(value) for key, value in values.items()}
    summary = {
        "checkpoint": str(args.checkpoint),
        "acceleration_multiplier": args.acceleration_multiplier,
        "windows": args.windows,
        "metrics": {
            key: {
                "mean": float(value.mean()),
                "median": float(value.median()),
                "p90": float(torch.quantile(value, 0.9)),
            }
            for key, value in tensors.items()
            if key != "responsibilities"
        },
        "mean_responsibilities": tensors["responsibilities"].mean(dim=0).tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
