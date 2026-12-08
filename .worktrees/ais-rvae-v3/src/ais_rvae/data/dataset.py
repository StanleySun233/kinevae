from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    def __init__(self, cache: dict | Path, split: int | None = None) -> None:
        self.cache = torch.load(cache, map_location="cpu", mmap=True, weights_only=False) if isinstance(cache, Path) else cache
        if split is None:
            self.indices = torch.arange(self.cache["context_features"].shape[0])
        else:
            self.indices = torch.where(self.cache["split_codes"] == split)[0]

    def __len__(self) -> int:
        return self.indices.numel()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = int(self.indices[index])
        return {
            "observations": self.cache["context_features"][row],
            "observation_mask": torch.ones_like(self.cache["context_features"][row], dtype=torch.bool),
            "context_times": self.cache["context_times"][row],
            "query_offsets": self.cache["query_offsets"],
            "targets": self.cache["targets"][row],
            "target_mask": self.cache["target_mask"][row],
            "track_index": self.cache["track_indices"][row],
            "cluster_index": self.cache["cluster_indices"][row],
            "region_index": self.cache["region_indices"][row],
            "file_index": self.cache["file_indices"][row],
            "example_id": self.cache["example_ids"][row],
        }
