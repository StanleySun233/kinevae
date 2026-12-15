from __future__ import annotations

from dataclasses import fields
from itertools import islice
from typing import Iterable

import torch
from torch import nn

from ais_rvae.contracts import ModelBatch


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
