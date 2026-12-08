from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable

import torch

from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.contracts import ModelBatch
from ais_rvae.runtime.devices import GPUMonitor, observe_gpus, select_device
from ais_rvae.runtime.records import complete_record, create_record, fail_record
from ais_rvae.runtime.trainer import TrainingResult, train_model


def collate_model_batch(rows: list[dict[str, torch.Tensor]]) -> ModelBatch:
    observations = torch.stack([row["observations"] for row in rows])
    return ModelBatch(
        observations=observations,
        targets=torch.stack([row["targets"] for row in rows]),
        observation_mask=torch.stack([row["observation_mask"] for row in rows]),
        target_mask=torch.stack([row["target_mask"] for row in rows]),
        context_times=torch.stack([row["context_times"] for row in rows]),
        example_ids=torch.stack([row["example_id"] for row in rows]),
        query_offsets=torch.stack([row["query_offsets"] for row in rows]),
        quality_labels=torch.zeros(
            observations.shape[:2], dtype=torch.int64, device=observations.device
        ),
        track_indices=torch.stack([row["track_index"] for row in rows]),
        cluster_indices=torch.stack([row["cluster_index"] for row in rows]),
        region_indices=torch.stack([row["region_index"] for row in rows]),
        file_indices=torch.stack([row["file_index"] for row in rows]),
    )


def run_training_experiment(
    model_name: str,
    model_config: ModelConfig,
    train_loader: Iterable[ModelBatch],
    validation_loader: Iterable[ModelBatch],
    artifact_dir: Path,
    lineage: dict,
    seed: int,
    maximum_steps: int,
    maximum_epochs: int = 100,
    validation_samples: int = 128,
    maximum_validation_batches: int | None = None,
    approved_devices: tuple[int, ...] = (0, 1),
    batch_transform: Callable[
        [ModelBatch], ModelBatch | tuple[ModelBatch, ModelBatch]
    ] | None = None,
    model_builder: Callable[[str, ModelConfig], torch.nn.Module] = build_model,
    evaluate_callback: Callable[[torch.nn.Module, torch.device], dict] | None = None,
) -> TrainingResult:
    create_record(artifact_dir, lineage)
    torch.manual_seed(seed)
    model = model_builder(model_name, model_config)
    try:
        occupancy = observe_gpus()
        device_index = select_device(occupancy, approved_devices)
        with GPUMonitor(artifact_dir / "gpu.csv"):
            result = train_model(
                model,
                train_loader,
                validation_loader,
                artifact_dir,
                maximum_steps=maximum_steps,
                maximum_epochs=maximum_epochs,
                validation_samples=validation_samples,
                maximum_validation_batches=maximum_validation_batches,
                batch_transform=batch_transform,
                device=f"cuda:{device_index}",
            )
            evaluation = evaluate_callback(model, torch.device(f"cuda:{device_index}")) if evaluate_callback else {}
        complete_record(
            artifact_dir,
            {
                "model": model_name,
                "seed": seed,
                "physical_gpu": device_index,
                "training": asdict(result),
                "evaluation": evaluation,
            },
        )
        return result
    except Exception as error:
        fail_record(artifact_dir, error)
        raise
