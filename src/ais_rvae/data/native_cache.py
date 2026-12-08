from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from ais_rvae.config import sha256_file


REGIONS = ["A", "BC", "S", "J", "G", "W", "P", "L"]
POINT_FEATURES = [
    "lon_deg",
    "lat_deg",
    "sog_kn",
    "cog_sin",
    "cog_cos",
    "heading_sin",
    "heading_cos",
]
TRACK_NUMERIC_FEATURES = [
    "start_lon_deg",
    "start_lat_deg",
    "end_lon_deg",
    "end_lat_deg",
    "length_m",
    "region_idx",
    "file_idx",
]
REQUIRED_SLOT_FIELDS = ("t", "lon", "lat", "sp", "co", "hd")


def _trig_pair(degrees: float) -> tuple[float, float]:
    radians = math.radians(float(degrees))
    return math.sin(radians), math.cos(radians)


def _dedupe_slots(slots: list[dict]) -> tuple[list[dict], int]:
    result = []
    seen = set()
    for slot in sorted(slots, key=lambda item: int(item["t"])):
        missing = [field for field in REQUIRED_SLOT_FIELDS if field not in slot]
        if missing:
            raise ValueError(f"AIS slot missing required fields: {missing}")
        key = (int(slot["t"]), round(float(slot["lon"]), 6), round(float(slot["lat"]), 6))
        if key in seen:
            continue
        seen.add(key)
        result.append(slot)
    return result, len(slots) - len(result)


def _region_keys(data: dict) -> list[str]:
    known = [region for region in REGIONS if region in data]
    extra = sorted(region for region in data if region not in REGIONS)
    return known + extra


def _point_row(slot: dict) -> list[float]:
    cog_sin, cog_cos = _trig_pair(slot["co"])
    heading_sin, heading_cos = _trig_pair(slot["hd"])
    return [
        float(slot["lon"]),
        float(slot["lat"]),
        float(slot["sp"]),
        cog_sin,
        cog_cos,
        heading_sin,
        heading_cos,
    ]


def _process_file(payload: tuple[int, str]) -> dict:
    file_idx, path_value = payload
    path = Path(path_value)
    raw_bytes = path.read_bytes()
    data = json.loads(raw_bytes)
    points = []
    point_times = []
    lengths = []
    track_numeric = []
    track_times = []
    track_ids = []
    vessel_types = []
    file_indices = []
    region_indices = []
    deduplicated_points = 0
    for region in _region_keys(data):
        region_idx = REGIONS.index(region) if region in REGIONS else len(REGIONS)
        for track in data[region]:
            if "id" not in track or "slots" not in track:
                raise ValueError(f"track in {path.name} missing id or slots")
            slots, removed = _dedupe_slots(track["slots"])
            deduplicated_points += removed
            if not slots:
                continue
            start = slots[0]
            end = slots[-1]
            points.extend(_point_row(slot) for slot in slots)
            point_times.extend(int(slot["t"]) for slot in slots)
            lengths.append(len(slots))
            track_numeric.append([
                float(start["lon"]),
                float(start["lat"]),
                float(end["lon"]),
                float(end["lat"]),
                float(track.get("len", 0) or 0),
                float(region_idx),
                float(file_idx),
            ])
            track_times.append([int(start["t"]), int(end["t"])])
            track_ids.append(str(track["id"]))
            vessel_types.append(str(track.get("tp", "")))
            file_indices.append(file_idx)
            region_indices.append(region_idx)
    return {
        "raw_file": {
            "name": path.name,
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        },
        "points": torch.tensor(points, dtype=torch.float32).reshape(-1, len(POINT_FEATURES)),
        "point_times": torch.tensor(point_times, dtype=torch.int64),
        "lengths": torch.tensor(lengths, dtype=torch.int32),
        "track_numeric": torch.tensor(track_numeric, dtype=torch.float32).reshape(-1, len(TRACK_NUMERIC_FEATURES)),
        "track_times": torch.tensor(track_times, dtype=torch.int64).reshape(-1, 2),
        "track_ids": track_ids,
        "vessel_types": vessel_types,
        "file_indices": file_indices,
        "region_indices": region_indices,
        "deduplicated_points": deduplicated_points,
    }


def _collect_results(files: list[Path], workers: int) -> list[dict]:
    payloads = [(index, str(path)) for index, path in enumerate(files)]
    if workers == 1:
        return [_process_file(payload) for payload in payloads]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_process_file, payloads))


def _concatenate(results: list[dict], key: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    tensors = [result[key] for result in results if result[key].numel()]
    return torch.cat(tensors, dim=0) if tensors else torch.empty(shape, dtype=dtype)


def _flatten(results: list[dict], key: str) -> list:
    return [value for result in results for value in result[key]]


def _encode(values: list[str]) -> tuple[torch.Tensor, list[str]]:
    vocabulary = sorted(set(values))
    lookup = {value: index for index, value in enumerate(vocabulary)}
    return torch.tensor([lookup[value] for value in values], dtype=torch.int64), vocabulary


def validate_native_cache(dataset: dict) -> None:
    offsets = dataset["offsets"]
    if offsets.ndim != 1 or not offsets.numel() or offsets[0].item() != 0:
        raise ValueError("first offset must be zero")
    if offsets[-1].item() != dataset["points"].shape[0]:
        raise ValueError("final offset must equal point count")
    if not torch.all(offsets[1:] >= offsets[:-1]):
        raise ValueError("offsets must be monotone")
    if not torch.isfinite(dataset["points"]).all():
        raise ValueError("point tensor contains non-finite values")
    if dataset["point_times"].shape[0] != dataset["points"].shape[0]:
        raise ValueError("point timestamps must align with point tensor")


def _tensor_manifest(dataset: dict) -> dict[str, dict]:
    return {
        key: {"shape": list(value.shape), "dtype": str(value.dtype)}
        for key, value in dataset.items()
        if torch.is_tensor(value)
    }


def build_native_cache(
    raw_root: Path,
    output_path: Path,
    manifest_path: Path,
    workers: int = 0,
    expected_files: int | None = None,
) -> dict:
    files = sorted(Path(raw_root).glob("202001*.json"))
    if not files:
        raise ValueError("no January 2020 JSON files found")
    if expected_files is not None and len(files) != expected_files:
        raise ValueError(f"expected {expected_files} January files, found {len(files)}")
    actual_workers = workers or min(8, os.cpu_count() or 1, len(files))
    results = _collect_results(files, actual_workers)
    lengths = _concatenate(results, "lengths", (0,), torch.int32)
    offsets = torch.empty(lengths.numel() + 1, dtype=torch.int64)
    offsets[0] = 0
    offsets[1:] = torch.cumsum(lengths.to(torch.int64), dim=0)
    track_ids = _flatten(results, "track_ids")
    vessel_types = _flatten(results, "vessel_types")
    track_id_codes, track_id_vocabulary = _encode(track_ids)
    vessel_type_codes, vessel_type_vocabulary = _encode(vessel_types)
    dataset = {
        "schema": {
            "name": "historical_ais_tensor_v1",
            "point_features": POINT_FEATURES,
            "track_numeric_features": TRACK_NUMERIC_FEATURES,
            "time_unit": "unix_seconds",
            "layout": "flat_points_with_track_offsets",
        },
        "source": {"raw_root": str(raw_root), "files": [path.name for path in files]},
        "points": _concatenate(results, "points", (0, len(POINT_FEATURES)), torch.float32),
        "point_times": _concatenate(results, "point_times", (0,), torch.int64),
        "offsets": offsets,
        "lengths": lengths,
        "track_numeric": _concatenate(results, "track_numeric", (0, len(TRACK_NUMERIC_FEATURES)), torch.float32),
        "track_times": _concatenate(results, "track_times", (0, 2), torch.int64),
        "track_meta": {
            "regions": REGIONS,
            "track_ids": track_ids,
            "track_id_codes": track_id_codes,
            "track_id_vocabulary": track_id_vocabulary,
            "vessel_types": vessel_types,
            "vessel_type_codes": vessel_type_codes,
            "vessel_type_vocabulary": vessel_type_vocabulary,
            "file_indices": torch.tensor(_flatten(results, "file_indices"), dtype=torch.int16),
            "region_indices": torch.tensor(_flatten(results, "region_indices"), dtype=torch.int16),
        },
    }
    validate_native_cache(dataset)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)
    point_times = dataset["point_times"]
    manifest = {
        "schema_version": 1,
        "raw_root": str(raw_root),
        "raw_files": [result["raw_file"] for result in results],
        "tensorizer_sha256": sha256_file(Path(__file__)),
        "cache_sha256": sha256_file(output_path),
        "tensors": _tensor_manifest(dataset),
        "point_features": POINT_FEATURES,
        "region_mapping": {region: index for index, region in enumerate(REGIONS)},
        "timestamp_range": [int(point_times.min()), int(point_times.max())],
        "deduplicated_points": sum(result["deduplicated_points"] for result in results),
        "invalid_values": 0,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return {
        "files": len(files),
        "tracks": int(lengths.numel()),
        "points": int(dataset["points"].shape[0]),
        "deduplicated_points": manifest["deduplicated_points"],
        "cache_sha256": manifest["cache_sha256"],
    }
