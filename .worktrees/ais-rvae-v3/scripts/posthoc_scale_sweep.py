import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.config import load_yaml
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions, natural_regime_mask
from ais_rvae.evaluation.runner import evaluate_model
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.paths import repository_file, require_repository_root, resolve_tensor_cache
from ais_rvae.runtime.runner import collate_model_batch


def _subset(dataset: WindowDataset, count: int, seed: int) -> Subset:
    generator = torch.Generator().manual_seed(seed)
    return Subset(dataset, torch.randperm(len(dataset), generator=generator)[:count].tolist())


def _conditions(suite: str, pilot: dict) -> dict[str, tuple]:
    if suite == "common_protocol":
        specs = corruption_conditions(pilot["corruptions"], "train")
        return {"clean": (None, None), **{name: (spec, None) for name, spec in specs.items()}}
    if suite == "unseen_corruption":
        return {name: (spec, None) for name, spec in corruption_conditions(pilot["corruptions"], "unseen_test").items()}
    if suite == "natural_regimes":
        return {name: (None, name) for name in ("observed_gap", "missing_channel", "low_speed", "turning")}
    if suite == "temporal_region_slices":
        return {"temporal_all": (None, None), **{f"region_{index}": (None, index) for index in range(8)}}
    raise ValueError(f"unknown suite: {suite}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True, choices=(0, 1))
    parser.add_argument("--scales", type=float, nargs="+", required=True)
    parser.add_argument("--dfs", type=float, nargs="+", default=(4.0,))
    parser.add_argument("--suites", nargs="+", default=("unseen_corruption", "natural_regimes"))
    args = parser.parse_args()
    root = require_repository_root()
    manifest = load_yaml(repository_file(root, args.manifest))
    pilot = load_yaml(root / "research/manifests/pilot_v1.yaml")
    model_settings = manifest["model"]
    config = ModelConfig(
        history_dim=model_settings["history_dim"],
        latent_dim=model_settings["latent_dim"],
        horizon=model_settings["horizon"],
        filter_hidden_size=model_settings["filter_hidden_size"],
        acceleration_scale=model_settings["acceleration_scale_m_per_s2"],
    )
    cache, _ = resolve_tensor_cache(manifest["data"], root, None)
    dataset = _subset(WindowDataset(cache, split=2), manifest["data"]["test_windows"], manifest["data"]["selection_seed"] + 2)
    loader = DataLoader(
        dataset,
        batch_size=manifest["training"]["batch_size"],
        shuffle=False,
        num_workers=manifest["training"]["workers"],
        pin_memory=True,
        persistent_workers=manifest["training"]["workers"] > 0,
        collate_fn=collate_model_batch,
    )
    checkpoint = repository_file(root, args.checkpoint)
    physical_gpu = select_device_row(observe_gpus(), (args.device,))
    cuda_ordinal = verify_cuda_device(physical_gpu)
    device = torch.device(f"cuda:{cuda_ordinal}")
    output_root = repository_file(root, args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for scale in args.scales:
        for degrees_of_freedom in args.dfs:
            model = build_model(args.model, config)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.likelihood_scale_multiplier = scale
            if hasattr(model, "student_t_df"):
                model.student_t_df = degrees_of_freedom
            model.to(device)
            model.eval()
            suffix = f"scale_{scale:g}_df_{degrees_of_freedom:g}" if hasattr(model, "student_t_df") else f"scale_{scale:g}"
            scale_root = output_root / suffix
            scale_root.mkdir(parents=True, exist_ok=True)
            suite_results = {}
            for suite in args.suites:
                torch.manual_seed(manifest["evaluation"]["prediction_seed"])
                condition_results = {}
                gpu_path = scale_root / f"{suite}.gpu.csv"
                with GPUMonitor(gpu_path, physical_gpu):
                    for name, (condition, selector) in _conditions(suite, pilot).items():
                        transform = None if condition is None else partial(apply_condition, spec=condition, seed=pilot["seeds"]["corruption_test"])
                        batch_selector = partial(natural_regime_mask, regime=selector) if isinstance(selector, str) else (lambda batch, region=selector: batch.region_indices == region) if isinstance(selector, int) else None
                        try:
                            condition_results[name] = evaluate_model(
                                model,
                                loader,
                                device,
                                samples=manifest["evaluation"]["predictive_samples"],
                                batch_transform=transform,
                                batch_selector=batch_selector,
                            )
                        except ValueError as error:
                            if "empty" not in str(error):
                                raise
                            condition_results[name] = {"status": "unsupported_empty_slice"}
                suite_results[suite] = condition_results
            (scale_root / "summary.json").write_text(json.dumps({"model": args.model, "checkpoint": str(args.checkpoint), "scale": scale, "degrees_of_freedom": degrees_of_freedom, "suites": suite_results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
