from __future__ import annotations

import json
from pathlib import Path

import torch


SPLIT_NAMES = ("train", "validation", "test")


def split_for_file_indices(file_indices: torch.Tensor) -> torch.Tensor:
    if file_indices.numel() and ((file_indices < 0).any() or (file_indices > 30).any()):
        raise ValueError("file indices must represent January days 1 through 31")
    splits = torch.full_like(file_indices, 2, dtype=torch.int8)
    splits[file_indices <= 20] = 0
    splits[(file_indices >= 21) & (file_indices <= 24)] = 1
    return splits


def identity_audit(track_ids: list[str], file_indices: torch.Tensor, region_indices: torch.Tensor) -> dict:
    occurrences: dict[str, list[tuple[int, int]]] = {}
    for track_id, file_index, region_index in zip(track_ids, file_indices.tolist(), region_indices.tolist()):
        occurrences.setdefault(track_id, []).append((file_index, region_index))
    recurring = {key: value for key, value in occurrences.items() if len(value) > 1}
    cross_region = sum(len({region for _, region in values}) > 1 for values in recurring.values())
    cross_split = 0
    for values in recurring.values():
        codes = split_for_file_indices(torch.tensor([day for day, _ in values]))
        cross_split += int(codes.unique().numel() > 1)
    return {
        "unique_track_ids": len(occurrences),
        "recurring_track_ids": len(recurring),
        "recurring_across_regions": cross_region,
        "recurring_across_temporal_splits": cross_split,
        "vessel_disjoint_supported": False,
        "reason": "raw track identifier semantics are not externally verified as stable vessel identity",
    }


def build_split_manifest(cache: dict, output_path: Path) -> dict:
    file_indices = cache["track_meta"]["file_indices"].to(torch.int64)
    region_indices = cache["track_meta"]["region_indices"].to(torch.int64)
    split_codes = split_for_file_indices(file_indices)
    manifest = {
        "schema_version": 1,
        "partitions": {
            name: torch.where(split_codes == code)[0].tolist()
            for code, name in enumerate(SPLIT_NAMES)
        },
        "day_ranges": {
            "train": ["2020-01-01", "2020-01-21"],
            "validation": ["2020-01-22", "2020-01-25"],
            "test": ["2020-01-26", "2020-01-31"],
        },
        "identity_audit": identity_audit(
            cache["track_meta"]["track_ids"], file_indices, region_indices
        ),
        "cluster_unit": "trajectory",
        "leave_region_out_regions": list(range(len(cache["track_meta"]["regions"]))),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
