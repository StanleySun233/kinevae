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
from ais_rvae.runtime.paths import (
    repository_file,
    require_repository_root,
    resolve_tensor_cache,
)
from ais_rvae.runtime.runner import collate_model_batch, run_training_experiment


def _subset(dataset: WindowDataset, count: int, seed: int) -> Subset:
    if count >= len(dataset):
        return Subset(dataset, list(range(len(dataset))))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def _builder(name: str, config: ModelConfig):
    if name in {"natra", "k2vae", "k2vae_official", "k2vae_official_v2", "mv_kalman_gru"}:
        return build_external(name, config)
    return build_model(name, config)


def _runner_defaults(manifest_path: Path) -> dict:
    manifest = load_yaml(manifest_path)
    models = manifest["models"]
    first_stage = models.get("first_stage")
    return {
        "manifest": manifest,
        "artifact_root": Path(manifest.get("artifacts", {}).get("root", "research/artifacts/icassp_ais_rvae_v1")),
        "experiment": manifest["experiments"][0]["id"],
        "maximum_steps": manifest["training"]["maximum_steps"],
        "models": tuple(first_stage or [*models["local"], *models["recent"]]),
    }


def _validate_run(training: dict, seed: int, maximum_steps: int) -> None:
    frozen_seed = training.get("seed", training.get("fixed_seed"))
    if frozen_seed is not None and seed != frozen_seed:
        raise ValueError(f"seed is not frozen: {seed}")
    if maximum_steps > training["maximum_steps"]:
        raise ValueError(f"maximum steps exceed frozen budget: {maximum_steps}")


def _experiment(manifest: dict, experiment_id: str) -> dict:
    for experiment in manifest["experiments"]:
        if experiment["id"] == experiment_id:
            return experiment
    raise ValueError(f"unknown experiment: {experiment_id}")


def _effective_settings(manifest: dict, experiment_id: str, overrides: dict) -> dict:
    data = manifest["data"]
    training = manifest["training"]
    evaluation = manifest["evaluation"]
    values = {
        "train_windows": data["train_windows"],
        "validation_windows": data["validation_windows"],
        "test_windows": data["test_windows"],
        "maximum_steps": training["maximum_steps"],
        "validation_samples": training["validation_samples"],
        "predictive_samples": evaluation["predictive_samples"],
        "workers": training["workers"],
        "acceleration_multiplier": 1.0,
    }
    if any(value <= 0 for value in overrides.values()):
        raise ValueError("run settings must be positive")
    experiment = _experiment(manifest, experiment_id)
    if experiment["kind"] == "formal" and overrides:
        raise ValueError("formal protocol override is not allowed")
    if experiment["kind"] == "engineering_smoke":
        allowed = experiment["settings"]
        for key, value in overrides.items():
            if key not in allowed or value != allowed[key]:
                raise ValueError(f"unregistered engineering smoke setting: {key}")
        values.update(allowed)
    values.update(overrides)
    if any(values[key] <= 0 for key in values):
        raise ValueError("run settings must be positive")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--manifest", type=Path, default=Path("research/manifests/v3_v1.yaml"))
    parser.add_argument("--maximum-steps", type=int)
    parser.add_argument("--train-windows", type=int)
    parser.add_argument("--validation-windows", type=int)
    parser.add_argument("--test-windows", type=int)
    parser.add_argument("--validation-samples", type=int)
    parser.add_argument("--predictive-samples", type=int)
    parser.add_argument("--acceleration-multiplier", type=float)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", type=int, choices=(0, 1))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    args = parser.parse_args()
    root = require_repository_root()
    manifest_path = repository_file(root, args.manifest)
    defaults = _runner_defaults(manifest_path)
    manifest = defaults["manifest"]
    training = manifest["training"]
    data = manifest["data"]
    evaluation = manifest["evaluation"]
    if args.model not in defaults["models"]:
        raise ValueError(f"model is not frozen in manifest: {args.model}")
    experiment = args.experiment or defaults["experiment"]
    overrides = {
        key: value
        for key, value in {
            "train_windows": args.train_windows,
            "validation_windows": args.validation_windows,
            "test_windows": args.test_windows,
            "maximum_steps": args.maximum_steps,
            "validation_samples": args.validation_samples,
            "predictive_samples": args.predictive_samples,
            "workers": args.workers,
            "acceleration_multiplier": args.acceleration_multiplier,
        }.items()
        if value is not None
    }
    settings = _effective_settings(manifest, experiment, overrides)
    _validate_run(training, args.seed, settings["maximum_steps"])
    if manifest.get("scene") == "icassp_ais_rvae_v3" or manifest.get("parent_scene") == "icassp_ais_rvae_v3":
        if args.artifact_root is not None:
            raise ValueError("v3 artifact root is frozen in the manifest")
        cache, data_cache_hash = resolve_tensor_cache(data, root, args.cache)
        artifact_root = repository_file(root, defaults["artifact_root"])
    else:
        cache = repository_file(root, args.cache or data["cache"])
        data_cache_hash = data.get("cache_sha256")
        if data_cache_hash is None:
            data_cache_hash = json.loads(
                (root / "research/manifests/windows_60x30_v1.json").read_text()
            )["cache_sha256"]
        artifact_root = repository_file(root, args.artifact_root or defaults["artifact_root"])
    torch.manual_seed(args.seed)
    train_dataset = _subset(WindowDataset(cache, split=0), settings["train_windows"], data["selection_seed"])
    validation_dataset = _subset(WindowDataset(cache, split=1), settings["validation_windows"], data["selection_seed"] + 1)
    test_dataset = _subset(WindowDataset(cache, split=2), settings["test_windows"], data["selection_seed"] + 2)
    loader_options = {
        "batch_size": training["batch_size"],
        "num_workers": settings["workers"],
        "pin_memory": True,
        "persistent_workers": settings["workers"] > 0,
        "collate_fn": collate_model_batch,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
    model = manifest.get("model", {})
    acceleration_scale = model.get("acceleration_scale_m_per_s2")
    if acceleration_scale is None:
        process_manifest = json.loads(Path("research/manifests/process_noise_v1.json").read_text())
        acceleration_scale = process_manifest["isotropic_scale_m_per_s2"]
    config = ModelConfig(
        history_dim=model.get("history_dim", 128),
        latent_dim=model.get("latent_dim", 16),
        horizon=model.get("horizon", 30),
        filter_hidden_size=model.get("filter_hidden_size", 64),
        acceleration_scale=acceleration_scale * settings["acceleration_multiplier"],
    )
    lineage = {
        "code_commit": current_code_commit(root),
        "scene_hash": sha256_file(root / "research/SCENE.md"),
        "data_cache_hash": data_cache_hash,
        "resolved_cache_path": str(cache),
        "split_manifest_hash": sha256_file(root / "research/manifests/split_v1.json"),
        "environment_hash": sha256_file(root / "research/manifests/environment_v1.json"),
        "training_manifest_hash": sha256_file(manifest_path),
        "experiment_manifest_hash": sha256_file(manifest_path),
        "model": args.model,
        "seed": args.seed,
        "experiment": experiment,
        "train_windows": settings["train_windows"],
        "validation_windows": settings["validation_windows"],
        "test_windows": settings["test_windows"],
        "maximum_steps": settings["maximum_steps"],
        "validation_samples": settings["validation_samples"],
        "maximum_validation_batches": training["maximum_validation_batches"],
        "batch_size": training["batch_size"],
        "workers": settings["workers"],
        "maximum_epochs": training["maximum_epochs"],
        "predictive_samples": settings["predictive_samples"],
        "acceleration_multiplier": settings["acceleration_multiplier"],
        "quality_augmentation": True,
    }
    artifact_dir = artifact_root / "experiments" / experiment / args.model / str(args.seed)
    callback = lambda model, device: evaluate_model(
        model,
        test_loader,
        device,
        samples=settings["predictive_samples"],
    )
    run_training_experiment(
        args.model,
        config,
        train_loader,
        validation_loader,
        artifact_dir,
        lineage,
        args.seed,
        settings["maximum_steps"],
        maximum_epochs=training["maximum_epochs"],
        validation_samples=settings["validation_samples"],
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
