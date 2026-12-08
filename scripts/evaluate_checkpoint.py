import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ais_rvae.baselines.external import build_external
from ais_rvae.baselines.kinematic import AdaptiveFilter, ConstantVelocity
from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.config import load_yaml
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.conditions import (
    apply_condition,
    corruption_conditions,
    natural_regime_mask,
)
from ais_rvae.evaluation.runner import evaluate_model
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device
from ais_rvae.runtime.lineage import current_code_commit
from ais_rvae.runtime.runner import collate_model_batch


def _subset(dataset: WindowDataset, count: int, seed: int) -> Subset:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def _build(name: str, config: ModelConfig):
    if name == "constant_velocity":
        return ConstantVelocity(config.horizon)
    if name == "adaptive_filter":
        return AdaptiveFilter(config.horizon)
    if name in {"natra", "k2vae", "mv_kalman_gru"}:
        return build_external(name, config)
    return build_model(name, config)


def _condition_set(suite: str, pilot: dict) -> dict[str, tuple]:
    if suite == "common_protocol":
        specs = corruption_conditions(pilot["corruptions"], "train")
        return {"clean": (None, None), **{name: (spec, None) for name, spec in specs.items()}}
    if suite == "unseen_corruption":
        specs = corruption_conditions(pilot["corruptions"], "unseen_test")
        return {name: (spec, None) for name, spec in specs.items()}
    if suite == "natural_regimes":
        return {
            name: (None, name)
            for name in ("observed_gap", "missing_channel", "low_speed", "turning")
        }
    if suite == "temporal_region_slices":
        return {
            "temporal_all": (None, None),
            **{f"region_{index}": (None, index) for index in range(8)},
        }
    raise ValueError(f"unknown suite: {suite}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", required=True, choices=(
        "common_protocol",
        "unseen_corruption",
        "natural_regimes",
        "temporal_region_slices",
    ))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", type=int, required=True, choices=(0, 1))
    parser.add_argument("--test-windows", type=int)
    parser.add_argument("--predictive-samples", type=int)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/windows_60x30_v1.pt"))
    parser.add_argument("--output-root", type=Path, default=Path("research/artifacts/icassp_ais_rvae_v1/evaluation"))
    args = parser.parse_args()
    experiment = load_yaml(Path("research/manifests/experiment_v1.yaml"))
    pilot = load_yaml(Path("research/manifests/pilot_v1.yaml"))
    data = experiment["data"]
    training = experiment["training"]
    evaluation = experiment["evaluation"]
    test_count = args.test_windows or data["test_windows"]
    samples = args.predictive_samples or evaluation["predictive_samples"]
    dataset = _subset(
        WindowDataset(args.cache, split=2),
        test_count,
        data["selection_seed"] + 2,
    )
    loader = DataLoader(
        dataset,
        batch_size=training["batch_size"],
        shuffle=False,
        num_workers=training["workers"],
        pin_memory=True,
        persistent_workers=training["workers"] > 0,
        collate_fn=collate_model_batch,
    )
    process = json.loads(Path("research/manifests/process_noise_v1.json").read_text())
    config = ModelConfig(
        history_dim=128,
        latent_dim=16,
        horizon=30,
        filter_hidden_size=64,
        acceleration_scale=process["isotropic_scale_m_per_s2"],
    )
    model = _build(args.model, config)
    if args.checkpoint is not None:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    device_index = select_device(observe_gpus(), (args.device,))
    device = torch.device(f"cuda:{device_index}")
    model.to(device)
    output = args.output_root / args.suite / args.model / str(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "run.log"
    log_path.write_text(f"start suite={args.suite} model={args.model}\n")
    results = {}
    with GPUMonitor(output / "gpu.csv"):
        for name, (spec, selector) in _condition_set(args.suite, pilot).items():
            transform = None if spec is None else partial(
                apply_condition,
                spec=spec,
                seed=pilot["seeds"]["corruption_test"],
            )
            if isinstance(selector, str):
                batch_selector = partial(natural_regime_mask, regime=selector)
            elif isinstance(selector, int):
                batch_selector = lambda batch, region=selector: batch.region_indices == region
            else:
                batch_selector = None
            prediction_path = output / name / "predictions.pt"
            try:
                metrics = evaluate_model(
                    model,
                    loader,
                    device,
                    samples=samples,
                    prediction_path=prediction_path,
                    batch_transform=transform,
                    batch_selector=batch_selector,
                )
                count = int(torch.load(prediction_path, weights_only=True)["scores"]["ADE"].numel())
                results[name] = {"status": "completed", "count": count, "metrics": metrics}
            except ValueError as error:
                if "empty" not in str(error):
                    raise
                results[name] = {"status": "unsupported_empty_slice", "count": 0}
            with log_path.open("a") as stream:
                stream.write(f"condition={name} status={results[name]['status']}\n")
    summary = {
        "model": args.model,
        "suite": args.suite,
        "seed": args.seed,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "code_commit": current_code_commit(),
        "test_windows": test_count,
        "predictive_samples": samples,
        "conditions": results,
        "status": "completed",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    with log_path.open("a") as stream:
        stream.write("complete\n")


if __name__ == "__main__":
    main()
