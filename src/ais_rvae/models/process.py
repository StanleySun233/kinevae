from __future__ import annotations

from dataclasses import dataclass

import torch

from ais_rvae.data.coordinates import KNOT_TO_MPS


@dataclass(frozen=True)
class ProcessEstimate:
    center: torch.Tensor
    component_scale: torch.Tensor
    scale: float
    samples: int


def _robust_estimate(acceleration: torch.Tensor, floor: float) -> ProcessEstimate:
    center = torch.quantile(acceleration, 0.5, dim=0)
    mad = torch.quantile((acceleration - center).abs(), 0.5, dim=0)
    component_scale = 1.4826 * mad
    isotropic = torch.sqrt(component_scale.square().mean()).clamp_min(floor)
    return ProcessEstimate(center, component_scale, float(isotropic), acceleration.shape[0])


def estimate_acceleration_scale(
    velocities: torch.Tensor,
    times: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    floor: float = 0.0001,
) -> torch.Tensor:
    if velocities.shape[:-1] != times.shape or velocities.shape[-1] != 2:
        raise ValueError("velocities and times must align as [...,T,2] and [...,T]")
    delta_t = times[..., 1:] - times[..., :-1]
    valid = (delta_t > 0) & (delta_t <= 30)
    if valid_mask is not None:
        valid &= valid_mask[..., 1:] & valid_mask[..., :-1]
    acceleration = (velocities[..., 1:, :] - velocities[..., :-1, :]) / delta_t[..., None].clamp_min(1)
    finite = torch.isfinite(acceleration).all(dim=-1)
    selected = acceleration[valid & finite]
    if not selected.numel():
        return velocities.new_tensor(floor)
    return selected.new_tensor(_robust_estimate(selected, floor).scale)


def estimate_acceleration_scale_from_cache(
    cache: dict,
    training_file_max: int = 20,
    floor: float = 0.0001,
) -> ProcessEstimate:
    points = cache["points"]
    times = cache["point_times"]
    lengths = cache["lengths"].to(torch.int64)
    file_indices = cache["track_meta"]["file_indices"].to(torch.int64)
    speed = points[:, 2] * KNOT_TO_MPS
    velocity = torch.stack((speed * points[:, 3], speed * points[:, 4]), dim=-1)
    delta_t = times[1:] - times[:-1]
    same_track = torch.ones(delta_t.shape[0], dtype=torch.bool)
    boundaries = cache["offsets"][1:-1] - 1
    same_track[boundaries] = False
    point_files = torch.repeat_interleave(file_indices, lengths)
    valid = (
        same_track
        & (point_files[:-1] <= training_file_max)
        & (delta_t > 0)
        & (delta_t <= 30)
    )
    acceleration = (velocity[1:] - velocity[:-1]) / delta_t[:, None].clamp_min(1)
    acceleration = acceleration[valid & torch.isfinite(acceleration).all(dim=-1)]
    if not acceleration.numel():
        raise ValueError("no valid training acceleration samples")
    return _robust_estimate(acceleration, floor)


def white_acceleration_covariance(
    delta_t: torch.Tensor, sigma_a: torch.Tensor | float
) -> torch.Tensor:
    eye = torch.eye(2, device=delta_t.device, dtype=delta_t.dtype)
    time = delta_t[..., None, None]
    q_pp = time.pow(4) * eye / 4
    q_pv = time.pow(3) * eye / 2
    q_vv = time.pow(2) * eye
    top = torch.cat((q_pp, q_pv), dim=-1)
    bottom = torch.cat((q_pv, q_vv), dim=-1)
    scale = torch.as_tensor(sigma_a, device=delta_t.device, dtype=delta_t.dtype)
    return scale.square() * torch.cat((top, bottom), dim=-2)
