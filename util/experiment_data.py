from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = ("train", "validation", "test")
WINDOW_FIELDS = (
    "observations",
    "context_times",
    "targets",
    "target_mask",
    "track_index",
    "cluster_index",
    "region_index",
    "file_index",
    "example_id",
)


def load_array(path):
    return torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False))


class WindowDataset:
    def __init__(self, root, split):
        directory = root / SPLITS[split]
        self.fields = {field: load_array(directory / f"{field}.npy") for field in WINDOW_FIELDS}
        self.offsets = load_array(directory / "query_offsets.npy")

    def __len__(self):
        return len(self.fields["observations"])

    def __getitem__(self, index):
        row = {name: value[index] for name, value in self.fields.items()}
        row["observation_mask"] = torch.ones_like(row["observations"], dtype=torch.bool)
        row["query_offsets"] = self.offsets
        return row


def social_cache():
    directory = DATA / "social"
    cache = {name: load_array(directory / f"{name}.npy") for name in ("points", "point_times", "offsets")}
    cache["track_meta"] = {"file_indices": load_array(directory / "file_indices.npy")}
    return cache
