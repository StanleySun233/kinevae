import math

import torch


class SynchronizedNeighborIndex:
    def __init__(self, native_cache: dict) -> None:
        points = native_cache["points"].float().cpu()
        times = native_cache["point_times"].to(torch.int64).cpu()
        offsets = native_cache["offsets"].to(torch.int64).cpu()
        tracks = torch.repeat_interleave(torch.arange(offsets.numel() - 1), offsets[1:] - offsets[:-1])
        order = torch.argsort(times, stable=True)
        self.raw_points = points
        self.times = times[order]
        self.points = points[order]
        self.tracks = tracks[order]
        file_indices = native_cache['track_meta']['file_indices'].to(torch.int64).cpu()
        self.splits = torch.bucketize(file_indices[tracks[order]], torch.tensor([21, 25]), right=True)
        self.max_per_timestamp = int(torch.unique_consecutive(self.times, return_counts=True)[1].max())

    def origins(self, example_ids: torch.Tensor, history_length: int) -> torch.Tensor:
        endpoints = example_ids.detach().to("cpu", dtype=torch.int64) + history_length - 1
        return self.raw_points[endpoints, :2]

    def query(
        self,
        times: torch.Tensor,
        origins_lonlat: torch.Tensor,
        excluded_tracks: torch.Tensor,
        max_neighbors: int,
        coordinate_scale: float,
        file_indices: torch.Tensor,
    ) -> torch.Tensor:
        if times.ndim != 2 or origins_lonlat.shape != (times.shape[0], 2):
            raise ValueError("times and origins must have shapes [B,L] and [B,2]")
        if excluded_tracks.shape != times.shape[:1]:
            raise ValueError("excluded tracks must have shape [B]")
        batch, length = times.shape
        flat_times = times.detach().to("cpu", dtype=torch.int64).reshape(-1)
        flat_origins = origins_lonlat.detach().to("cpu", dtype=torch.float32).repeat_interleave(length, dim=0)
        flat_tracks = excluded_tracks.detach().to("cpu", dtype=torch.int64).repeat_interleave(length)
        left = torch.searchsorted(self.times, flat_times)
        span = torch.arange(self.max_per_timestamp)
        candidate_indices = left[:, None] + span
        in_range = candidate_indices < self.times.numel()
        safe_indices = candidate_indices.clamp_max(self.times.numel() - 1)
        same_time = self.times[safe_indices] == flat_times[:, None]
        candidate_valid = in_range & same_time & (self.tracks[safe_indices] != flat_tracks[:, None])
        requested_splits = torch.bucketize(file_indices.detach().to('cpu', dtype=torch.int64),
                                          torch.tensor([21, 25]), right=True).repeat_interleave(length)
        candidate_valid &= self.splits[safe_indices] == requested_splits[:, None]
        candidates = self.points[safe_indices]
        longitude = candidates[..., 0]
        latitude = candidates[..., 1]
        origin_longitude = flat_origins[:, None, 0]
        origin_latitude = flat_origins[:, None, 1]
        east = (longitude - origin_longitude) * torch.cos(origin_latitude * math.pi / 180) * 111320
        north = (latitude - origin_latitude) * 110540
        speed = candidates[..., 2] * 0.514444
        velocity_east = speed * candidates[..., 3]
        velocity_north = speed * candidates[..., 4]
        features = torch.stack((east, north, velocity_east, velocity_north, torch.zeros_like(east), torch.zeros_like(east)), dim=-1)
        distance = torch.linalg.vector_norm(features[..., :2], dim=-1)
        distance = torch.where(candidate_valid, distance, torch.full_like(distance, float("inf")))
        values, ranks = torch.topk(distance, k=min(max_neighbors, self.max_per_timestamp), dim=-1, largest=False)
        selected = torch.gather(features, 1, ranks[..., None].expand(-1, -1, features.shape[-1])) / coordinate_scale
        valid = torch.isfinite(values)
        selected = torch.where(valid[..., None], selected, torch.full_like(selected, 1e9))
        if selected.shape[1] < max_neighbors:
            padding = torch.full((selected.shape[0], max_neighbors - selected.shape[1], 6), 1e9)
            selected = torch.cat((selected, padding), dim=1)
        return selected.reshape(batch, length, max_neighbors, 6).permute(1, 0, 2, 3).contiguous()
