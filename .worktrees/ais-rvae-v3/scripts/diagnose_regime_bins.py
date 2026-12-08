import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.config import load_yaml
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.evaluation.conditions import apply_condition, corruption_conditions, natural_regime_mask, select_batch
from ais_rvae.evaluation.runner import prediction_scores
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device_row, verify_cuda_device
from ais_rvae.runtime.paths import repository_file, require_repository_root, resolve_tensor_cache
from ais_rvae.runtime.runner import collate_model_batch
from ais_rvae.runtime.trainer import _move_batch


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


def summarize_bins(q: torch.Tensor, scores: dict[str, torch.Tensor], bins: int = 5) -> list[dict]:
    q = q.flatten().to(torch.float64)
    if q.numel() == 0:
        return []
    probabilities = torch.linspace(0, 1, bins + 1, dtype=q.dtype)
    edges = torch.quantile(q, probabilities)
    rows = []
    for index in range(bins):
        if index == bins - 1:
            mask = (q >= edges[index]) & (q <= edges[index + 1])
        else:
            mask = (q >= edges[index]) & (q < edges[index + 1])
        if not mask.any():
            continue
        row = {
            "bin": index,
            "count": int(mask.sum()),
            "q_low": float(edges[index]),
            "q_high": float(edges[index + 1]),
            "q_mean": float(q[mask].mean()),
        }
        row.update({key: float(value[mask].to(torch.float64).mean()) for key, value in scores.items()})
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True, choices=(0, 1))
    parser.add_argument("--suites", nargs="+", required=True)
    parser.add_argument("--split", type=int, default=2, choices=(1, 2))
    parser.add_argument("--windows", type=int)
    parser.add_argument("--predictive-samples", type=int, default=128)
    parser.add_argument("--bins", type=int, default=5)
    args = parser.parse_args()
    if args.predictive_samples <= 0 or args.bins <= 0:
        raise ValueError("predictive samples and bins must be positive")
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
    model_name = manifest["models"]["first_stage"][0]
    model = build_model(model_name, config)
    checkpoint = repository_file(root, args.checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    cache, cache_hash = resolve_tensor_cache(manifest["data"], root, None)
    count = args.windows or (manifest["data"]["validation_windows"] if args.split == 1 else manifest["data"]["test_windows"])
    dataset = _subset(WindowDataset(cache, split=args.split), count, manifest["data"]["selection_seed"] + args.split)
    loader = DataLoader(
        dataset,
        batch_size=manifest["training"]["batch_size"],
        shuffle=False,
        num_workers=manifest["training"]["workers"],
        pin_memory=True,
        persistent_workers=manifest["training"]["workers"] > 0,
        collate_fn=collate_model_batch,
    )
    physical_gpu = select_device_row(observe_gpus(), (args.device,))
    cuda_ordinal = verify_cuda_device(physical_gpu)
    device = torch.device(f"cuda:{cuda_ordinal}")
    model.to(device).eval()
    output = repository_file(root, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(args.checkpoint),
        "cache_sha256": cache_hash,
        "split": args.split,
        "windows": count,
        "predictive_samples": args.predictive_samples,
        "bins": args.bins,
        "suites": {},
    }
    with GPUMonitor(output.with_suffix(".gpu.csv"), physical_gpu), torch.no_grad():
        for suite in args.suites:
            suite_result = {}
            for case, (condition, selector) in _suite_cases(suite, pilot).items():
                q_values = []
                score_values = {key: [] for key in ("ADE", "FDE", "EnergyScore", "NLL", "CoverageError80", "CoverageError95")}
                transform = None if condition is None else partial(apply_condition, spec=condition, seed=pilot["seeds"]["corruption_test"])
                for batch in loader:
                    moved = _move_batch(batch, device)
                    if transform is not None:
                        moved = transform(moved)
                    if isinstance(selector, str):
                        mask = natural_regime_mask(moved, regime=selector)
                    elif isinstance(selector, int):
                        mask = moved.region_indices == selector
                    else:
                        mask = torch.ones(moved.batch_size, dtype=torch.bool, device=device)
                    if not mask.any():
                        continue
                    moved = select_batch(moved, mask)
                    prediction = model(moved, samples=args.predictive_samples)
                    scores = prediction_scores(prediction, moved.targets, moved.target_mask)
                    q_values.append(model.observation_innovation(moved).cpu())
                    for key in score_values:
                        score_values[key].append(scores[key].cpu())
                if not q_values:
                    suite_result[case] = {"status": "unsupported_empty_slice"}
                else:
                    suite_result[case] = {"status": "completed", "bins": summarize_bins(torch.cat(q_values), {key: torch.cat(value) for key, value in score_values.items()}, args.bins)}
            summary["suites"][suite] = suite_result
    output.write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
