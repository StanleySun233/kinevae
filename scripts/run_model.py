import argparse
import subprocess
from pathlib import Path

from torch.utils.data import DataLoader

from ais_rvae.baselines.matched import ModelConfig
from ais_rvae.config import sha256_file
from ais_rvae.data.dataset import WindowDataset
from ais_rvae.runtime.runner import collate_model_batch, run_training_experiment
from ais_rvae.runtime.augmentation import quality_augmentation


MODEL_NAMES = (
    "gru",
    "gru_cvae",
    "student_t",
    "generic_gate",
    "oracle_quality",
    "ais_rvae_no_cf",
    "ais_rvae",
    "ais_rvae_diagonal",
)


def _source_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--maximum-steps", type=int, required=True)
    parser.add_argument("--maximum-epochs", type=int, default=100)
    parser.add_argument("--validation-samples", type=int, default=128)
    parser.add_argument("--maximum-validation-batches", type=int)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/windows_60x30_v1.pt"))
    parser.add_argument("--artifact-root", type=Path, default=Path("research/artifacts/icassp_ais_rvae_v1"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--history-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--filter-hidden-size", type=int, default=64)
    parser.add_argument("--acceleration-scale", type=float, required=True)
    parser.add_argument("--quality-augmentation", action="store_true")
    args = parser.parse_args()
    train_dataset = WindowDataset(args.cache, split=0)
    validation_dataset = WindowDataset(args.cache, split=1)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
        "collate_fn": collate_model_batch,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)
    lineage = {
        "scene_hash": sha256_file(Path("research/SCENE.md")),
        "data_cache_hash": sha256_file(args.cache),
        "split_manifest_hash": sha256_file(Path("research/manifests/split_v1.json")),
        "environment_hash": sha256_file(Path("research/manifests/environment_v1.json")),
        "training_manifest_hash": sha256_file(Path("research/manifests/training_v1.yaml")),
        "source_commit": _source_commit(),
        "model": args.model,
        "seed": args.seed,
        "quality_augmentation": args.quality_augmentation,
    }
    config = ModelConfig(
        history_dim=args.history_dim,
        latent_dim=args.latent_dim,
        horizon=30,
        filter_hidden_size=args.filter_hidden_size,
        acceleration_scale=args.acceleration_scale,
    )
    artifact_dir = args.artifact_root / args.model / str(args.seed)
    run_training_experiment(
        args.model,
        config,
        train_loader,
        validation_loader,
        artifact_dir,
        lineage,
        args.seed,
        args.maximum_steps,
        maximum_epochs=args.maximum_epochs,
        validation_samples=args.validation_samples,
        maximum_validation_batches=args.maximum_validation_batches,
        batch_transform=(
            lambda batch: quality_augmentation(batch, seed=2026001)
            if args.quality_augmentation
            else None
        ),
    )


if __name__ == "__main__":
    main()
