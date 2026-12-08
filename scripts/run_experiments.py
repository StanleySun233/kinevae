import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ais_rvae.baselines.external import build_external
from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.config import load_yaml, sha256_file
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.runner import evaluate_model
from ais_rvae.runtime.augmentation import quality_pair
from ais_rvae.runtime.lineage import current_code_commit
from ais_rvae.runtime.runner import collate_model_batch, run_training_experiment


def _subset(dataset: WindowDataset, count: int, seed: int) -> Subset:
    if count >= len(dataset):
        return Subset(dataset, list(range(len(dataset))))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def _builder(name: str, config: ModelConfig):
    if name in {"natra", "k2vae", "mv_kalman_gru"}:
        return build_external(name, config)
    return build_model(name, config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--experiment", default="common_protocol")
    parser.add_argument("--maximum-steps", type=int)
    parser.add_argument("--train-windows", type=int)
    parser.add_argument("--validation-windows", type=int)
    parser.add_argument("--test-windows", type=int)
    parser.add_argument("--validation-samples", type=int)
    parser.add_argument("--predictive-samples", type=int)
    parser.add_argument("--acceleration-multiplier", type=float, default=1.0)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", type=int, choices=(0, 1))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/windows_60x30_v1.pt"))
    parser.add_argument("--artifact-root", type=Path, default=Path("research/artifacts/icassp_ais_rvae_v1"))
    args = parser.parse_args()
    manifest = load_yaml(Path("research/manifests/experiment_v1.yaml"))
    training = manifest["training"]
    data = manifest["data"]
    evaluation = manifest["evaluation"]
    train_count = args.train_windows or data["train_windows"]
    validation_count = args.validation_windows or data["validation_windows"]
    test_count = args.test_windows or data["test_windows"]
    workers = training["workers"] if args.workers is None else args.workers
    validation_samples = args.validation_samples or training["validation_samples"]
    maximum_steps = args.maximum_steps or training["maximum_steps"]
    predictive_samples = args.predictive_samples or evaluation["predictive_samples"]
    torch.manual_seed(args.seed)
    train_dataset = _subset(WindowDataset(args.cache, split=0), train_count, data["selection_seed"])
    validation_dataset = _subset(WindowDataset(args.cache, split=1), validation_count, data["selection_seed"] + 1)
    test_dataset = _subset(WindowDataset(args.cache, split=2), test_count, data["selection_seed"] + 2)
    loader_options = {
        "batch_size": training["batch_size"],
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": workers > 0,
        "collate_fn": collate_model_batch,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
    process_manifest = json.loads(Path("research/manifests/process_noise_v1.json").read_text())
    config = ModelConfig(
        history_dim=128,
        latent_dim=16,
        horizon=30,
        filter_hidden_size=64,
        acceleration_scale=process_manifest["isotropic_scale_m_per_s2"] * args.acceleration_multiplier,
    )
    lineage = {
        "code_commit": current_code_commit(),
        "scene_hash": sha256_file(Path("research/SCENE.md")),
        "data_cache_hash": json.loads(Path("research/manifests/windows_60x30_v1.json").read_text())["cache_sha256"],
        "split_manifest_hash": sha256_file(Path("research/manifests/split_v1.json")),
        "environment_hash": sha256_file(Path("research/manifests/environment_v1.json")),
        "training_manifest_hash": sha256_file(Path("research/manifests/training_v1.yaml")),
        "experiment_manifest_hash": sha256_file(Path("research/manifests/experiment_v1.yaml")),
        "model": args.model,
        "seed": args.seed,
        "experiment": args.experiment,
        "train_windows": train_count,
        "validation_windows": validation_count,
        "test_windows": test_count,
        "maximum_steps": maximum_steps,
        "predictive_samples": predictive_samples,
        "acceleration_multiplier": args.acceleration_multiplier,
        "quality_augmentation": True,
    }
    artifact_dir = args.artifact_root / "experiments" / args.experiment / args.model / str(args.seed)
    callback = lambda model, device: evaluate_model(
        model,
        test_loader,
        device,
        samples=predictive_samples,
    )
    run_training_experiment(
        args.model,
        config,
        train_loader,
        validation_loader,
        artifact_dir,
        lineage,
        args.seed,
        maximum_steps,
        maximum_epochs=training["maximum_epochs"],
        validation_samples=validation_samples,
        maximum_validation_batches=training["maximum_validation_batches"],
        batch_transform=lambda batch: quality_pair(
            batch, seed=2026001
        ),
        model_builder=_builder,
        evaluate_callback=callback,
        approved_devices=(args.device,) if args.device is not None else (0, 1),
    )


if __name__ == "__main__":
    main()
