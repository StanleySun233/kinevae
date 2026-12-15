from dataclasses import fields

import torch

from model.contracts import ModelBatch
from util.evaluation.conditions import select_batch
from util.experiment_data import WindowDataset
from util.runtime.augmentation import quality_pair
from util.runtime.runner import collate_model_batch
from util.runtime.trainer import _move_batch


class TensorBatches:
    def __init__(self, data, batch_size=256, shuffle=False):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        n = self.data.batch_size
        indices = torch.randperm(n) if self.shuffle else torch.arange(n)
        indices = indices.to(self.data.observations.device)
        for start in range(0, n, self.batch_size):
            yield select_batch(self.data, indices[start:start + self.batch_size])


def merge_batches(batches):
    values = {}
    for field in fields(batches[0]):
        parts = [getattr(batch, field.name) for batch in batches]
        values[field.name] = torch.cat(parts) if torch.is_tensor(parts[0]) else parts[0]
    return ModelBatch(**values)


def load_split(cache, split, count, device, log, augment=False):
    dataset = WindowDataset(cache, split=split)
    if len(dataset) < count:
        raise ValueError(f"Split {split} has {len(dataset)} windows, expected {count}")
    chunks = []
    for start in range(0, count, 256):
        batch = collate_model_batch([dataset[i] for i in range(start, min(start + 256, count))])
        if augment:
            batch = quality_pair(batch, seed=2026001)[0]
        chunks.append(batch)
        if start % 8192 == 0:
            log("tensor_preparation", split=split, rows=min(start + 256, count), total=count)
    return _move_batch(merge_batches(chunks), device)
