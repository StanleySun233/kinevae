import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ais_rvae.baselines.external import build_external
from ais_rvae.baselines.kinematic import AdaptiveFilter, ConstantVelocity
from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.config import load_yaml, sha256_file
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions, natural_regime_mask
from ais_rvae.evaluation.runner import evaluate_model
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.lineage import current_code_commit
from ais_rvae.runtime.paths import repository_file, require_repository_root, resolve_tensor_cache
from ais_rvae.runtime.records import complete_record, fail_record, reserve_record
from ais_rvae.runtime.runner import collate_model_batch


def _subset(dataset: WindowDataset, count: int, seed: int) -> Subset:
    generator = torch.Generator().manual_seed(seed)
    return Subset(dataset, torch.randperm(len(dataset), generator=generator)[:count].tolist())


def _build(name: str, config: ModelConfig):
    if name == "constant_velocity":
        return ConstantVelocity(config.horizon)
    if name == "adaptive_filter":
        return AdaptiveFilter(config.horizon)
    if name in {"natra", "k2vae", "k2vae_official", "k2vae_official_v2", "mv_kalman_gru"}:
        return build_external(name, config)
    return build_model(name, config)


def _condition_set(suite: str, pilot: dict) -> dict[str, tuple]:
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


def _validate_v3_conditions(manifest: dict, suite: str) -> None:
    root = require_repository_root()
    pilot = load_yaml(root / "research/manifests/pilot_v1.yaml")
    if set(manifest["evaluation"]["blocks"][suite]["conditions"]) != set(_condition_set(suite, pilot)):
        raise ValueError(f"v3 condition contract mismatch for {suite}")


def _validate_v3_model(manifest: dict, model: str) -> str:
    if model in manifest["models"]["first_stage"]:
        return "candidate"
    controls = manifest["models"]["evaluation_controls"]
    if model in controls["learned"]:
        return "learned_control"
    if model in controls["nonlearned"]:
        return "nonlearned_control"
    raise ValueError(f"model is not registered in manifest: {model}")


def _is_compatible_manifest(manifest: dict) -> bool:
    scene = str(manifest.get("scene", ""))
    parent = str(manifest.get("parent_scene", ""))
    return scene.startswith("icassp_ais_rvae_v") or parent.startswith("icassp_ais_rvae_v")


def _evaluation_protocol(manifest: dict, experiment_id: str, overrides: dict) -> dict:
    evaluation = manifest["evaluation"]
    values = {"test_windows": manifest["data"]["test_windows"], "predictive_samples": evaluation["predictive_samples"]}
    experiment = next((item for item in evaluation["experiments"] if item["id"] == experiment_id), None)
    if experiment is None:
        raise ValueError(f"unknown evaluation experiment: {experiment_id}")
    if any(value <= 0 for value in overrides.values()):
        raise ValueError("evaluation settings must be positive")
    if experiment["kind"] == "formal" and overrides:
        raise ValueError("formal evaluation override is not allowed")
    if experiment["kind"] == "engineering_smoke":
        for key, value in overrides.items():
            if key not in experiment or value != experiment[key]:
                raise ValueError(f"unregistered evaluation smoke setting: {key}")
        values.update({key: experiment[key] for key in ("test_windows", "predictive_samples")})
    values.update(overrides)
    return {**values, **experiment}


def _checkpoint_source(checkpoint: Path, model: str, source_experiment: str, manifest_digest: str) -> dict:
    status = json.loads((checkpoint.parent / "status.json").read_text())
    lineage = json.loads((checkpoint.parent / "lineage.json").read_text())
    if status.get("state") != "completed":
        raise ValueError("checkpoint source is not completed")
    if lineage.get("model") != model or lineage.get("experiment") != source_experiment:
        raise ValueError("checkpoint source lineage does not match evaluation")
    if lineage.get("experiment_manifest_hash") != manifest_digest:
        raise ValueError("checkpoint source lineage has a different manifest")
    return {"path": str(checkpoint), "sha256": sha256_file(checkpoint), "lineage": lineage}


def _evaluation_directory(root: Path, manifest: dict, protocol: dict, suite: str, model: str, seed: int, source: dict) -> Path:
    identity = source.get("sha256", "nonlearned")
    return repository_file(root, manifest["artifacts"]["root"]) / "evaluation" / protocol["id"] / suite / model / str(seed) / identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", required=True, choices=("common_protocol", "unseen_corruption", "natural_regimes", "temporal_region_slices"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--experiment", default="bounded_v1")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", type=int, required=True, choices=(0, 1))
    parser.add_argument("--test-windows", type=int)
    parser.add_argument("--predictive-samples", type=int)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("research/manifests/v3_v1.yaml"))
    args = parser.parse_args()
    root = require_repository_root()
    manifest_path = repository_file(root, args.manifest)
    manifest = load_yaml(manifest_path)
    pilot = load_yaml(root / "research/manifests/pilot_v1.yaml")
    if not _is_compatible_manifest(manifest):
        raise ValueError("AIS-RVAE evaluation requires a registered v3-compatible manifest")
    model_kind = _validate_v3_model(manifest, args.model)
    _validate_v3_conditions(manifest, args.suite)
    seed = manifest["training"]["seed"] if args.seed is None else args.seed
    if seed != manifest["training"]["seed"]:
        raise ValueError(f"seed is not frozen: {seed}")
    overrides = {key: value for key, value in {"test_windows": args.test_windows, "predictive_samples": args.predictive_samples}.items() if value is not None}
    protocol = _evaluation_protocol(manifest, args.experiment, overrides)
    digest = sha256_file(manifest_path)
    if model_kind == "nonlearned_control":
        if args.checkpoint is not None:
            raise ValueError("nonlearned control does not accept a checkpoint")
        source = {"kind": model_kind}
    else:
        if args.checkpoint is None:
            raise ValueError("learned evaluation requires a checkpoint")
        checkpoint = repository_file(root, args.checkpoint)
        source_experiment = protocol["source_experiments"][0]
        if model_kind == "learned_control" and len(protocol["source_experiments"]) > 1:
            source_experiment = protocol["source_experiments"][1]
        source = _checkpoint_source(checkpoint, args.model, source_experiment, digest)
    cache, cache_hash = resolve_tensor_cache(manifest["data"], root, args.cache)
    torch.manual_seed(manifest["evaluation"]["prediction_seed"])
    dataset = _subset(WindowDataset(cache, split=2), protocol["test_windows"], manifest["data"]["selection_seed"] + 2)
    loader = DataLoader(dataset, batch_size=manifest["training"]["batch_size"], shuffle=False, num_workers=manifest["training"]["workers"], pin_memory=True, persistent_workers=manifest["training"]["workers"] > 0, collate_fn=collate_model_batch)
    model_settings = manifest["model"]
    config = ModelConfig(history_dim=model_settings["history_dim"], latent_dim=model_settings["latent_dim"], horizon=model_settings["horizon"], filter_hidden_size=model_settings["filter_hidden_size"], acceleration_scale=model_settings["acceleration_scale_m_per_s2"])
    model = _build(args.model, config)
    if model_kind != "nonlearned_control":
        model.load_state_dict(torch.load(source["path"], map_location="cpu", weights_only=True))
    physical_gpu = select_device_row(observe_gpus(), (args.device,))
    cuda_ordinal = verify_cuda_device(physical_gpu)
    output = _evaluation_directory(root, manifest, protocol, args.suite, args.model, seed, source)
    identity = {"model": args.model, "suite": args.suite, "seed": seed, "protocol": protocol, "manifest_sha256": digest, "source": source, "resolved_cache_path": str(cache), "data_cache_hash": cache_hash, "prediction_seed": manifest["evaluation"]["prediction_seed"], "physical_gpu": {**physical_gpu, "cuda_ordinal": cuda_ordinal}}
    reserve_record(output, identity)
    try:
        device = torch.device(f"cuda:{cuda_ordinal}")
        model.to(device)
        results = {}
        with GPUMonitor(output / "gpu.csv", physical_gpu):
            for name, (condition, selector) in _condition_set(args.suite, pilot).items():
                transform = None if condition is None else partial(apply_condition, spec=condition, seed=pilot["seeds"]["corruption_test"])
                batch_selector = partial(natural_regime_mask, regime=selector) if isinstance(selector, str) else (lambda batch, region=selector: batch.region_indices == region) if isinstance(selector, int) else None
                prediction_path = output / name / "predictions.pt"
                try:
                    metrics = evaluate_model(model, loader, device, samples=protocol["predictive_samples"], prediction_path=prediction_path, batch_transform=transform, batch_selector=batch_selector)
                    count = int(torch.load(prediction_path, weights_only=True)["scores"]["ADE"].numel())
                    results[name] = {"status": "completed", "count": count, "metrics": metrics}
                except ValueError as error:
                    if "empty" not in str(error):
                        raise
                    results[name] = {"status": "unsupported_empty_slice", "count": 0}
        summary = {**identity, "code_commit": current_code_commit(root), "conditions": results, "status": "completed"}
        (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        complete_record(output, summary)
    except Exception as error:
        fail_record(output, error)
        raise


if __name__ == "__main__":
    main()
