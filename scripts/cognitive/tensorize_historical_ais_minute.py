import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline


INPUT = Path("/home/sijin/workspace/enc_llm/data/traffic/data.pt")
OUTPUT = Path("/home/sijin/workspace/enc_llm/data/traffic/data_minute.pt")


def ceil_minute(value):
    return ((int(value) + 59) // 60) * 60


def floor_minute(value):
    return (int(value) // 60) * 60


def unique_time_points(times, points):
    order = np.argsort(times)
    times = times[order]
    points = points[order]
    unique_times, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
    if len(unique_times) == len(times):
        return times, points
    values = np.zeros((len(unique_times), points.shape[1]), dtype=np.float64)
    np.add.at(values, inverse, points)
    values /= counts[:, None]
    return unique_times, values


def normalize_pair(values, start):
    pair = values[:, start:start + 2]
    norm = np.linalg.norm(pair, axis=1, keepdims=True)
    values[:, start:start + 2] = pair / np.where(norm > 0, norm, 1.0)


def interpolate_track(times, points):
    times, points = unique_time_points(times.astype(np.float64), points.astype(np.float64))
    minute_start = ceil_minute(times[0])
    minute_end = floor_minute(times[-1])
    if minute_start > minute_end or len(times) < 2:
        return np.empty((0,), dtype=np.int64), np.empty((0, points.shape[1]), dtype=np.float32)
    minute_times = np.arange(minute_start, minute_end + 1, 60, dtype=np.int64)
    spline = CubicSpline(times, points, axis=0, bc_type="natural")
    minute_points = spline(minute_times.astype(np.float64)).astype(np.float32)
    normalize_pair(minute_points, 3)
    normalize_pair(minute_points, 5)
    return minute_times, minute_points


def convert(source, min_points):
    points = source["points"].cpu().numpy()
    times = source["point_times"].cpu().numpy()
    offsets = source["offsets"].cpu().numpy()
    minute_points = []
    minute_times = []
    lengths = []
    minute_track_times = []
    minute_offsets = [0]
    kept_indices = []
    for index in range(len(offsets) - 1):
        start = offsets[index]
        end = offsets[index + 1]
        track_times, track_points = interpolate_track(times[start:end], points[start:end])
        if len(track_times) < min_points:
            continue
        minute_times.append(track_times)
        minute_points.append(track_points)
        lengths.append(len(track_times))
        minute_offsets.append(minute_offsets[-1] + len(track_times))
        kept_indices.append(index)
        if len(track_times):
            minute_track_times.append([int(track_times[0]), int(track_times[-1])])
        else:
            minute_track_times.append([0, 0])
    return minute_times, minute_points, minute_offsets, lengths, minute_track_times, kept_indices


def concatenate(values, shape, dtype):
    non_empty = [value for value in values if len(value)]
    if non_empty:
        return torch.from_numpy(np.concatenate(non_empty, axis=0)).to(dtype)
    return torch.empty(shape, dtype=dtype)


def filter_meta(track_meta, kept_indices, track_count):
    filtered = {}
    index_tensor = torch.tensor(kept_indices, dtype=torch.long)
    for key, value in track_meta.items():
        if torch.is_tensor(value) and value.numel() == track_count:
            filtered[key] = value[index_tensor]
        elif isinstance(value, list) and len(value) == track_count:
            filtered[key] = [value[index] for index in kept_indices]
        else:
            filtered[key] = value
    return filtered


def build_dataset(input_path, min_points):
    source = torch.load(input_path, map_location="cpu", weights_only=False)
    minute_times, minute_points, offsets, lengths, minute_track_times, kept_indices = convert(source, min_points)
    index_tensor = torch.tensor(kept_indices, dtype=torch.long)
    schema = dict(source["schema"])
    schema.update({
        "name": "historical_ais_minute_tensor_v1",
        "minute_alignment": "HH:MM:00",
        "interpolation": "cubic_spline",
        "layout": "flat_minute_points_with_track_offsets",
        "min_points_per_track": min_points,
    })
    return {
        "schema": schema,
        "source": {
            "input": str(input_path),
            "raw_source": source.get("source", {}),
            "tracks_in": int(source["lengths"].numel()),
            "tracks_out": len(kept_indices),
        },
        "minute_points": concatenate(minute_points, (0, source["points"].shape[1]), torch.float32),
        "minute_times": concatenate(minute_times, (0,), torch.int64),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "lengths": torch.tensor(lengths, dtype=torch.int32),
        "minute_track_times": torch.tensor(minute_track_times, dtype=torch.int64),
        "source_track_indices": index_tensor.to(torch.int64),
        "track_numeric": source["track_numeric"][index_tensor],
        "track_times": source["track_times"][index_tensor],
        "track_meta": filter_meta(source["track_meta"], kept_indices, int(source["lengths"].numel())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(INPUT))
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--min-points", type=int, default=20)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(Path(args.input), args.min_points)
    torch.save(dataset, output)
    print(json.dumps({
        "output": str(output),
        "tracks": int(dataset["lengths"].numel()),
        "minute_points": int(dataset["minute_points"].shape[0]),
        "tracks_with_minutes": int((dataset["lengths"] > 0).sum()),
        "min_points": args.min_points,
        "alignment": dataset["schema"]["minute_alignment"],
        "interpolation": dataset["schema"]["interpolation"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
