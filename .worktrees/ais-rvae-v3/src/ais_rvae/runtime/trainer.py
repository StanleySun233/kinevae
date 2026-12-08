from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import nn

from ais_rvae.contracts import ModelBatch


@dataclass(frozen=True)
class TrainingResult:
    steps: int
    best_epoch: int | None
    best_energy_score: float | None
    best_clean_ade: float | None
    parameter_count: int


def _move_batch(batch: ModelBatch, device: torch.device) -> ModelBatch:
    values = {}
    for field in fields(batch):
        value = getattr(batch, field.name)
        values[field.name] = value.to(device) if torch.is_tensor(value) else value
    return ModelBatch(**values)


def _energy_and_ade(
    samples: torch.Tensor,
    predictive_mean: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_distance = torch.linalg.vector_norm(samples - targets[:, None], dim=-1).mean(dim=1)
    pairwise = torch.linalg.vector_norm(
        samples[:, :, None] - samples[:, None, :], dim=-1
    ).mean(dim=(1, 2))
    energy = (target_distance - 0.5 * pairwise)[mask].mean()
    ade = torch.linalg.vector_norm(predictive_mean - targets, dim=-1)[mask].mean()
    return energy, ade


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: Iterable[ModelBatch],
    device: torch.device,
    samples: int,
    maximum_batches: int | None,
) -> tuple[float, float]:
    model.eval()
    energy_values = []
    ade_values = []
    batches = loader if maximum_batches is None else islice(loader, maximum_batches)
    for batch in batches:
        moved = _move_batch(batch, device)
        prediction = model(moved, samples=samples)
        energy, ade = _energy_and_ade(
            prediction.predictive_samples,
            prediction.predictive_mean(),
            moved.targets,
            moved.target_mask,
        )
        energy_values.append(energy)
        ade_values.append(ade)
    if not energy_values:
        raise ValueError("validation loader is empty")
    return float(torch.stack(energy_values).mean()), float(torch.stack(ade_values).mean())


def train_model(
    model: nn.Module,
    train_loader: Iterable[ModelBatch],
    validation_loader: Iterable[ModelBatch],
    output_dir: Path,
    maximum_steps: int,
    maximum_epochs: int = 100,
    patience: int = 10,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    validation_samples: int = 128,
    clean_ade_reference: float | None = None,
    maximum_validation_batches: int | None = None,
    batch_transform: Callable[
        [ModelBatch], ModelBatch | tuple[ModelBatch, ModelBatch]
    ] | None = None,
    device: torch.device | str = "cpu",
) -> TrainingResult:
    device = torch.device(device)
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("training requires trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = 0
    best_epoch = None
    best_energy = None
    best_ade = None
    epochs_without_improvement = 0
    for epoch in range(maximum_epochs):
        model.train()
        for batch in train_loader:
            moved = _move_batch(batch, device)
            paired = None
            if batch_transform is not None:
                transformed = batch_transform(moved)
                if isinstance(transformed, tuple):
                    moved, paired = transformed
                else:
                    moved = transformed
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(
                moved,
                quality_labels=moved.quality_labels,
                paired_batch=paired,
            )
            total = losses["total"]
            if not torch.isfinite(total):
                raise FloatingPointError(f"non-finite training loss at step {steps}")
            total.backward()
            optimizer.step()
            steps += 1
            if steps >= maximum_steps:
                break
        energy, ade = _validate(
            model,
            validation_loader,
            device,
            validation_samples,
            maximum_validation_batches,
        )
        clean_allowed = clean_ade_reference is None or ade <= clean_ade_reference * 1.05
        improved = clean_allowed and (best_energy is None or energy < best_energy)
        if improved:
            best_epoch = epoch
            best_energy = energy
            best_ade = ade
            epochs_without_improvement = 0
            torch.save(model.state_dict(), output_dir / "best.pt")
        else:
            epochs_without_improvement += 1
        if steps >= maximum_steps or epochs_without_improvement >= patience:
            break
    result = TrainingResult(
        steps=steps,
        best_epoch=best_epoch,
        best_energy_score=best_energy,
        best_clean_ade=best_ade,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
    )
    best_path = output_dir / "best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    (output_dir / "training.json").write_text(json.dumps(asdict(result), indent=2, sort_keys=True))
    return result
