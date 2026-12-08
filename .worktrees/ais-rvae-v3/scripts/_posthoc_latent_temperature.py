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


def _suite_cases(suite: str, pilot: dict) -> dict:
    if suite == "common_protocol":
        specs = corruption_conditions(pilot["corruptions"], "train")
        return {"clean": (None, None), **{name: (spec, None) for name, spec in specs.items()}}
    if suite == "unseen_corruption":
        return {name: (spec, None) for name, spec in corruption_conditions(pilot["corruptions"], "unseen_test").items()}
    if suite == "natural_regimes":
        return {case: (None, case) for case in ("observed_gap", "missing_channel", "low_speed", "turning")}
    if suite == "temporal_region_slices":
        return {"temporal_all": (None, None), **{f"region_{index}": (None, index) for index in range(8)}}
    raise ValueError(f"unsupported suite: {suite}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True, choices=(0, 1))
    parser.add_argument("--low-factors", type=float, nargs="+", required=True)
    parser.add_argument("--high-factors", type=float, nargs="+", default=(1.0,))
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--suites", nargs="+", default=("natural_regimes",))
    parser.add_argument("--split", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    root = require_repository_root()
    manifest = load_yaml(repository_file(root, args.manifest))
    pilot = load_yaml(root / "research/manifests/pilot_v1.yaml")
    settings = manifest["model"]
    config = ModelConfig(
        history_dim=settings["history_dim"],
        latent_dim=settings["latent_dim"],
        horizon=settings["horizon"],
        filter_hidden_size=settings["filter_hidden_size"],
        acceleration_scale=settings["acceleration_scale_m_per_s2"],
    )
    cache, _ = resolve_tensor_cache(manifest["data"], root, None)
    dataset = _subset(
        WindowDataset(cache, split=args.split),
        manifest["data"]["validation_windows"] if args.split == 1 else manifest["data"]["test_windows"],
        manifest["data"]["selection_seed"] + args.split,
    )
    loader = DataLoader(
        dataset,
        batch_size=manifest["training"]["batch_size"],
        shuffle=False,
        num_workers=manifest["training"]["workers"],
        pin_memory=True,
        persistent_workers=manifest["training"]["workers"] > 0,
        collate_fn=collate_model_batch,
    )
    output_root = repository_file(root, args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint = repository_file(root, args.checkpoint)
    physical_gpu = select_device_row(observe_gpus(), (args.device,))
    cuda_ordinal = verify_cuda_device(physical_gpu)
    device = torch.device(f"cuda:{cuda_ordinal}")
    for low_factor in args.low_factors:
        for high_factor in args.high_factors:
            model = build_model(
                "adaptive_residual_masked_hetero_robust_student_t_scale15_regime_calibrated_low015_high11_latenttemp05_high1",
                config,
            )
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.latent_temperature_low_factor = low_factor
            model.latent_temperature_high_factor = high_factor
            model.latent_temperature_threshold = args.threshold
            model.latent_temperature_temperature = args.temperature
            model.to(device)
            name = f"low_{low_factor:g}_high_{high_factor:g}_threshold_{args.threshold:g}_temperature_{args.temperature:g}"
            suites = {}
            with GPUMonitor(output_root / f"{name}.gpu.csv", physical_gpu):
                for suite in args.suites:
                    results = {}
                    for case, (condition, selector) in _suite_cases(suite, pilot).items():
                        transform = None if condition is None else partial(
                            apply_condition,
                            spec=condition,
                            seed=pilot["seeds"]["corruption_test"],
                        )
                        batch_selector = (
                            partial(natural_regime_mask, regime=selector)
                            if isinstance(selector, str)
                            else (lambda batch, region=selector: batch.region_indices == region)
                            if isinstance(selector, int)
                            else None
                        )
                        torch.manual_seed(manifest["evaluation"]["prediction_seed"])
                        try:
                            results[case] = evaluate_model(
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
                            results[case] = {"status": "unsupported_empty_slice"}
                    suites[suite] = results
            (output_root / f"{name}.json").write_text(
                json.dumps(
                    {
                        "model": "v23_latent_temperature_posthoc",
                        "checkpoint": str(args.checkpoint),
                        "low_factor": low_factor,
                        "high_factor": high_factor,
                        "threshold": args.threshold,
                        "temperature": args.temperature,
                        "split": args.split,
                        "predictive_samples": manifest["evaluation"]["predictive_samples"],
                        "suites": suites,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )


if __name__ == "__main__":
    main()
