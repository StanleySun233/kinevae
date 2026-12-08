from __future__ import annotations

from dataclasses import replace

import torch

from ais_rvae.contracts import ModelBatch
from ais_rvae.data.corruptions import (
    CorruptionSpec,
    apply_corruption,
    reanchor_position_corruption,
)


def _spec(example_id: int) -> CorruptionSpec:
    mode = example_id % 6
    if mode == 0:
        return CorruptionSpec(family="none")
    if mode == 1:
        return CorruptionSpec(family="position", position_sigma_m=30.0)
    if mode == 2:
        return CorruptionSpec(family="sog", sog_sigma_kn=1.0)
    if mode == 3:
        return CorruptionSpec(
            family="joint",
            position_sigma_m=30.0,
            velocity_sigma_mps=0.514444,
            rho=0.6,
        )
    if mode == 4:
        return CorruptionSpec(family="random_dropout", dropout_fraction=0.1)
    return CorruptionSpec(family="block_dropout", dropout_fraction=0.2)


def quality_augmentation(batch: ModelBatch, seed: int) -> ModelBatch:
    if batch.example_ids is None or batch.context_times is None:
        raise ValueError("quality augmentation requires example ids and context times")
    observations = []
    masks = []
    times = []
    labels = []
    adjusted_targets = []
    for row, example_id in enumerate(batch.example_ids.tolist()):
        query_offsets = batch.query_offsets
        if query_offsets is not None and query_offsets.ndim == 2:
            query_offsets = query_offsets[row:row + 1]
        single = ModelBatch(
            observations=batch.observations[row:row + 1],
            targets=batch.targets[row:row + 1],
            observation_mask=batch.observation_mask[row:row + 1],
            target_mask=batch.target_mask[row:row + 1],
            context_times=batch.context_times[row:row + 1],
            example_ids=batch.example_ids[row:row + 1],
            query_offsets=query_offsets,
        )
        corrupted = apply_corruption(single, _spec(int(example_id)), seed)
        reanchored = reanchor_position_corruption(single, corrupted, _spec(int(example_id)))
        observations.append(reanchored.observations[0])
        masks.append(reanchored.observation_mask[0])
        times.append(reanchored.context_times[0])
        labels.append(corrupted.quality_labels[0])
        adjusted_targets.append(reanchored.targets[0])
    return ModelBatch(
        observations=torch.stack(observations),
        targets=torch.stack(adjusted_targets),
        observation_mask=torch.stack(masks),
        target_mask=batch.target_mask,
        context_times=torch.stack(times),
        example_ids=batch.example_ids,
        query_offsets=batch.query_offsets,
        quality_labels=torch.stack(labels),
        track_indices=batch.track_indices,
        cluster_indices=batch.cluster_indices,
        region_indices=batch.region_indices,
        file_indices=batch.file_indices,
    )


def quality_pair(batch: ModelBatch, seed: int) -> tuple[ModelBatch, ModelBatch]:
    clean = replace(
        batch,
        quality_labels=torch.zeros(
            batch.observations.shape[:2],
            dtype=torch.int64,
            device=batch.observations.device,
        ),
    )
    return quality_augmentation(batch, seed), clean
