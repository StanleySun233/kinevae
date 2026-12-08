from __future__ import annotations

import torch


EARTH_RADIUS_M = 6371008.8
KNOT_TO_MPS = 0.514444


def local_enu(
    lon_deg: torch.Tensor,
    lat_deg: torch.Tensor,
    origin_lon_deg: torch.Tensor,
    origin_lat_deg: torch.Tensor,
) -> torch.Tensor:
    lon_delta = torch.deg2rad(lon_deg - origin_lon_deg)
    lat_delta = torch.deg2rad(lat_deg - origin_lat_deg)
    east = EARTH_RADIUS_M * torch.cos(torch.deg2rad(origin_lat_deg)) * lon_delta
    north = EARTH_RADIUS_M * lat_delta
    return torch.stack((east, north), dim=-1)


def sog_cog_to_velocity(sog_kn: torch.Tensor, cog_deg: torch.Tensor) -> torch.Tensor:
    angle = torch.deg2rad(cog_deg)
    speed = sog_kn * KNOT_TO_MPS
    return torch.stack((speed * torch.sin(angle), speed * torch.cos(angle)), dim=-1)


def point_features_to_state(points: torch.Tensor, origin_index: int) -> torch.Tensor:
    position = local_enu(points[:, 0], points[:, 1], points[origin_index, 0], points[origin_index, 1])
    speed = points[:, 2] * KNOT_TO_MPS
    velocity = torch.stack((speed * points[:, 3], speed * points[:, 4]), dim=-1)
    return torch.cat((position, velocity), dim=-1)
