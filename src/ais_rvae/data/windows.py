from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ais_rvae.config import sha256_file
from ais_rvae.data.coordinates import local_enu
from ais_rvae.data.splits import split_for_file_indices


@dataclass(frozen=True)
class TrackWindow:
    context_indices: torch.Tensor
    query_times: torch.Tensor
    targets: torch.Tensor
    target_mask: torch.Tensor


def _interpolate_queries(
    times: torch.Tensor,
    positions: torch.Tensor,
    query_times: torch.Tensor,
    max_gap_seconds: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    query_shape = query_times.shape
    flattened_queries = query_times.reshape(-1)
    right = torch.searchsorted(times, flattened_queries)
    targets = torch.zeros(flattened_queries.shape[0], 2, dtype=positions.dtype)
    mask = torch.zeros(flattened_queries.shape[0], dtype=torch.bool)
    exact = (right < times.numel()) & (
        times[right.clamp_max(times.numel() - 1)] == flattened_queries
    )
    if exact.any():
        targets[exact] = positions[right[exact]]
        mask[exact] = True
    between = ~exact & (right > 0) & (right < times.numel())
    if between.any():
        selected = torch.where(between)[0]
        left_indices = right[selected] - 1
        right_indices = right[selected]
        left_times = times[left_indices]
        right_times = times[right_indices]
        valid = (right_times > left_times) & ((right_times - left_times) <= max_gap_seconds)
        valid_selected = selected[valid]
        if valid_selected.numel():
            left_indices = left_indices[valid]
            right_indices = right_indices[valid]
            left_times = left_times[valid]
            right_times = right_times[valid]
            fraction = (flattened_queries[valid_selected] - left_times).to(positions.dtype)
            fraction /= (right_times - left_times).to(positions.dtype)
            targets[valid_selected] = positions[left_indices] + fraction[:, None] * (
                positions[right_indices] - positions[left_indices]
            )
            mask[valid_selected] = True
    return targets.reshape(*query_shape, 2), mask.reshape(query_shape)


def track_windows(
    times: torch.Tensor,
    positions: torch.Tensor,
    context: int = 60,
    horizon: int = 30,
    stride: int = 10,
    query_interval_seconds: int = 10,
    max_gap_seconds: int = 30,
) -> list[TrackWindow]:
    if times.ndim != 1 or positions.shape != (times.numel(), 2):
        raise ValueError("times and positions must align as [N] and [N,2]")
    if times.numel() < context + 1:
        return []
    if not torch.all(times[1:] >= times[:-1]):
        raise ValueError("track timestamps must be monotone")
    windows = []
    query_offsets = torch.arange(1, horizon + 1, dtype=torch.int64) * query_interval_seconds
    for start in range(0, times.numel() - context, stride):
        context_indices = torch.arange(start, start + context, dtype=torch.int64)
        query_times = times[start + context - 1] + query_offsets
        targets, mask = _interpolate_queries(times, positions, query_times, max_gap_seconds)
        if mask.any():
            windows.append(TrackWindow(context_indices, query_times, targets, mask))
    return windows


def build_window_cache(
    native_cache: dict,
    output_path: Path,
    context: int = 60,
    horizon: int = 30,
    stride: int = 10,
    query_interval_seconds: int = 10,
    max_gap_seconds: int = 30,
) -> dict:
    contexts: list[torch.Tensor] = []
    context_indices: list[torch.Tensor] = []
    context_times: list[torch.Tensor] = []
    query_times: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    target_masks: list[torch.Tensor] = []
    track_indices: list[torch.Tensor] = []
    region_indices: list[torch.Tensor] = []
    file_indices: list[torch.Tensor] = []
    split_codes: list[torch.Tensor] = []
    example_ids: list[torch.Tensor] = []
    offsets = native_cache["offsets"]
    points = native_cache["points"]
    times = native_cache["point_times"]
    track_regions = native_cache["track_meta"]["region_indices"]
    track_files = native_cache["track_meta"]["file_indices"]
    query_offsets_int = torch.arange(1, horizon + 1, dtype=torch.int64) * query_interval_seconds
    context_offsets = torch.arange(context, dtype=torch.int64)
    for track_index in range(offsets.numel() - 1):
        first = int(offsets[track_index])
        last = int(offsets[track_index + 1])
        track_points = points[first:last]
        track_times = times[first:last]
        if track_times.numel() < context + 1:
            continue
        starts = torch.arange(0, track_times.numel() - context, stride, dtype=torch.int64)
        local_indices = starts[:, None] + context_offsets[None]
        track_query_times = track_times[starts + context - 1, None] + query_offsets_int[None]
        raw_targets, mask = _interpolate_queries(
            track_times,
            track_points[:, :2],
            track_query_times,
            max_gap_seconds,
        )
        valid_windows = mask.any(dim=1)
        if not valid_windows.any():
            continue
        starts = starts[valid_windows]
        local_indices = local_indices[valid_windows]
        track_query_times = track_query_times[valid_windows]
        raw_targets = raw_targets[valid_windows]
        mask = mask[valid_windows]
        context_points = track_points[local_indices]
        origin = context_points[:, -1]
        position = local_enu(
            context_points[..., 0],
            context_points[..., 1],
            origin[:, None, 0],
            origin[:, None, 1],
        )
        speed = context_points[..., 2] * 0.514444
        velocity = torch.stack(
            (speed * context_points[..., 3], speed * context_points[..., 4]), dim=-1
        )
        state = torch.cat((position, velocity), dim=-1)
        interpolated = local_enu(
            raw_targets[..., 0],
            raw_targets[..., 1],
            origin[:, None, 0],
            origin[:, None, 1],
        )
        interpolated[~mask] = 0
        count = starts.numel()
        contexts.append(state)
        context_indices.append(local_indices + first)
        context_times.append(track_times[local_indices])
        query_times.append(track_query_times)
        targets.append(interpolated)
        target_masks.append(mask)
        track_indices.append(torch.full((count,), track_index, dtype=torch.int64))
        region_indices.append(torch.full((count,), int(track_regions[track_index]), dtype=torch.int16))
        file_indices.append(torch.full((count,), int(track_files[track_index]), dtype=torch.int16))
        split_code = int(split_for_file_indices(track_files[track_index:track_index + 1])[0])
        split_codes.append(torch.full((count,), split_code, dtype=torch.int8))
        example_ids.append(starts + first)
    if not contexts:
        raise ValueError("no valid windows generated")
    cache = {
        "schema": {
            "name": "ais_windows_60x30_v1",
            "context_features": ["position_east", "position_north", "velocity_east", "velocity_north"],
            "coordinate_origin": "last_context_position",
            "query_interval_seconds": query_interval_seconds,
            "max_bracketing_gap_seconds": max_gap_seconds,
        },
        "context_features": torch.cat(contexts),
        "context_indices": torch.cat(context_indices),
        "context_times": torch.cat(context_times),
        "query_times": torch.cat(query_times),
        "query_offsets": torch.arange(1, horizon + 1, dtype=torch.float32) * query_interval_seconds,
        "targets": torch.cat(targets),
        "target_mask": torch.cat(target_masks),
        "track_indices": torch.cat(track_indices),
        "cluster_indices": torch.cat(track_indices),
        "region_indices": torch.cat(region_indices),
        "file_indices": torch.cat(file_indices),
        "split_codes": torch.cat(split_codes),
        "example_ids": torch.cat(example_ids),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_path)
    return cache


def write_window_manifest(
    cache: dict,
    cache_path: Path,
    native_cache_path: Path,
    manifest_path: Path,
) -> dict:
    if not torch.isfinite(cache["context_features"]).all() or not torch.isfinite(cache["targets"]).all():
        raise ValueError("window cache contains non-finite values")
    split_names = ("train", "validation", "test")
    manifest = {
        "schema_version": 1,
        "cache_path": str(cache_path),
        "cache_sha256": sha256_file(cache_path),
        "native_cache_path": str(native_cache_path),
        "native_cache_sha256": sha256_file(native_cache_path) if native_cache_path.exists() else None,
        "tensors": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in cache.items()
            if torch.is_tensor(value)
        },
        "split_window_counts": {
            name: int((cache["split_codes"] == code).sum())
            for code, name in enumerate(split_names)
        },
        "valid_target_fraction": float(cache["target_mask"].to(torch.float64).mean()),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
