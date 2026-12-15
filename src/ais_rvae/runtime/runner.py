import torch

from ais_rvae.contracts import ModelBatch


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
