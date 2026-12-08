from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable

import torch

from ais_rvae.baselines.matched import ModelConfig, build_model
from ais_rvae.contracts import ModelBatch
from ais_rvae.runtime.devices import (
    GPUMonitor,
    observe_gpus,
    select_device_row,
    verify_cuda_device,
)
from ais_rvae.runtime.records import complete_record, fail_record, reserve_record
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
    reserved = False
    try:
        occupancy = observe_gpus()
        physical_gpu = select_device_row(occupancy, approved_devices)
        cuda_ordinal = verify_cuda_device(physical_gpu)
        recorded_lineage = {
            **lineage,
            "physical_gpu": {
                "index": physical_gpu["index"],
                "uuid": physical_gpu["uuid"],
                "name": physical_gpu["name"],
                "cuda_ordinal": cuda_ordinal,
            },
        }
        reserve_record(artifact_dir, recorded_lineage)
        reserved = True
        torch.manual_seed(seed)
        model = model_builder(model_name, model_config)
        device = torch.device(f"cuda:{cuda_ordinal}")
        with GPUMonitor(artifact_dir / "gpu.csv", physical_gpu):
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
                device=device,
            )
            evaluation = evaluate_callback(model, device) if evaluate_callback else {}
        complete_record(
            artifact_dir,
            {
                "model": model_name,
                "seed": seed,
                "physical_gpu": physical_gpu["index"],
                "training": asdict(result),
                "evaluation": evaluation,
            },
        )
        return result
    except Exception as error:
        if reserved:
            fail_record(artifact_dir, error)
        raise
