import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.distributions import StudentT
from torch.utils.data import DataLoader, Subset

from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.config import load_yaml
from ais_rvae.contracts import Prediction
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions, natural_regime_mask
from ais_rvae.evaluation.runner import evaluate_model
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.paths import repository_file, require_repository_root, resolve_tensor_cache
from ais_rvae.runtime.runner import collate_model_batch


class InnovationCalibratedModel(nn.Module):
    def __init__(self, base: nn.Module, low_factor: float, high_factor: float, threshold: float, temperature: float) -> None:
        super().__init__()
        self.base = base
        self.low_factor = low_factor
        self.high_factor = high_factor
        self.threshold = threshold
        self.temperature = temperature

    def forward(self, batch, samples: int = 128) -> Prediction:
        prediction = self.base(batch, samples=samples)
        innovation = self.base.observation_innovation(batch)
        factor = self.low_factor + (self.high_factor - self.low_factor) * torch.sigmoid(
            (innovation - self.threshold) / self.temperature
        )
        scale = prediction.likelihood_scale * factor[:, None, None, None]
        draws = StudentT(
            prediction.likelihood_degrees_of_freedom,
            prediction.component_means,
            scale,
        ).rsample()
        return Prediction(
            component_means=prediction.component_means,
            samples=draws,
            likelihood_scale=scale,
            component_logits=prediction.component_logits,
            filter_output=prediction.filter_output,
            motion_loc=prediction.motion_loc,
            motion_scale=prediction.motion_scale,
            state_samples=prediction.state_samples,
            likelihood_family=prediction.likelihood_family,
            likelihood_degrees_of_freedom=prediction.likelihood_degrees_of_freedom,
        )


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


def _predictive_samples(manifest: dict, override: int | None) -> int:
    samples = manifest["evaluation"]["predictive_samples"] if override is None else override
    if samples <= 0:
        raise ValueError("predictive samples must be positive")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True, choices=(0, 1))
    parser.add_argument("--low-factors", type=float, nargs="+", required=True)
    parser.add_argument("--high-factors", type=float, nargs="+", default=(1.0,))
    parser.add_argument("--thresholds", type=float, nargs="+", required=True)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--predictive-samples", type=int)
    parser.add_argument("--suites", nargs="+", default=("natural_regimes", "unseen_corruption"))
    parser.add_argument("--split", type=int, default=2, choices=(1, 2))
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
    checkpoint = repository_file(root, args.checkpoint)
    output_root = repository_file(root, args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    predictive_samples = _predictive_samples(manifest, args.predictive_samples)
    physical_gpu = select_device_row(observe_gpus(), (args.device,))
    cuda_ordinal = verify_cuda_device(physical_gpu)
    device = torch.device(f"cuda:{cuda_ordinal}")
    for low_factor in args.low_factors:
        for high_factor in args.high_factors:
            for threshold in args.thresholds:
                base = build_model("adaptive_residual_masked_hetero_robust_student_t_scale15_df20", config)
                base.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                base.likelihood_scale_multiplier = 1.5
                base.student_t_df = 20.0
                model = InnovationCalibratedModel(base, low_factor, high_factor, threshold, args.temperature).to(device)
                name = f"low_{low_factor:g}_high_{high_factor:g}_threshold_{threshold:g}_temperature_{args.temperature:g}"
                suites = {}
                with GPUMonitor(output_root / f"{name}.gpu.csv", physical_gpu):
                    for suite in args.suites:
                        cases = _suite_cases(suite, pilot)
                        result = {}
                        for case, (condition, selector) in cases.items():
                            transform = None if condition is None else partial(apply_condition, spec=condition, seed=pilot["seeds"]["corruption_test"])
                            batch_selector = partial(natural_regime_mask, regime=selector) if isinstance(selector, str) else (lambda batch, region=selector: batch.region_indices == region) if isinstance(selector, int) else None
                            torch.manual_seed(manifest["evaluation"]["prediction_seed"])
                            try:
                                result[case] = evaluate_model(
                                    model,
                                    loader,
                                    device,
                                    samples=predictive_samples,
                                    batch_transform=transform,
                                    batch_selector=batch_selector,
                                )
                            except ValueError as error:
                                if "empty" not in str(error):
                                    raise
                                result[case] = {"status": "unsupported_empty_slice"}
                        suites[suite] = result
                (output_root / f"{name}.json").write_text(
                    json.dumps(
                        {
                            "model": "v20_innovation_regime_calibration_posthoc",
                            "checkpoint": str(args.checkpoint),
                            "low_factor": low_factor,
                            "high_factor": high_factor,
                            "threshold": threshold,
                            "temperature": args.temperature,
                            "split": args.split,
                            "predictive_samples": predictive_samples,
                            "suites": suites,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )


if __name__ == "__main__":
    main()
