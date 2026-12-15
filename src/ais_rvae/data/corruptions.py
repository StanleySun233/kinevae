from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace

import torch

from ais_rvae.contracts import ModelBatch
from ais_rvae.data.coordinates import KNOT_TO_MPS


@dataclass(frozen=True)
class CorruptionSpec:
    family: str
    position_sigma_m: float = 0.0
    sog_sigma_kn: float = 0.0
    cog_sigma_deg: float = 0.0
    velocity_sigma_mps: float = 0.0
    time_sigma_s: float = 0.0
    dropout_fraction: float = 0.0
    rho: float = 0.0


@dataclass(frozen=True)
class CorruptedBatch:
    observations: torch.Tensor
    observation_mask: torch.Tensor
    context_times: torch.Tensor
    quality_labels: torch.Tensor


def reanchor_position_corruption(
    batch: ModelBatch,
    corrupted: CorruptedBatch,
    spec: CorruptionSpec,
) -> ModelBatch:
    if spec.family not in {"position", "joint"}:
        return replace(
            batch,
            observations=corrupted.observations,
            observation_mask=corrupted.observation_mask,
            context_times=corrupted.context_times,
            quality_labels=corrupted.quality_labels,
        )
    valid = corrupted.observation_mask[:, -1, :2].all(dim=-1)
    offset = corrupted.observations[:, -1, :2]
    offset = torch.where(valid[:, None], offset, torch.zeros_like(offset))
    observations = corrupted.observations.clone()
    observations[..., :2] -= offset[:, None, :]
    targets = batch.targets - offset[:, None, :]
    return replace(
        batch,
        observations=observations,
        observation_mask=corrupted.observation_mask,
        context_times=corrupted.context_times,
        targets=targets,
        quality_labels=corrupted.quality_labels,
    )


def joint_covariance(
    rho: float,
    sigma_position: float,
    sigma_velocity: float,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if abs(rho) >= 1:
        raise ValueError("rho must be strictly between -1 and 1")
    identity = torch.eye(2, device=device, dtype=dtype)
    correlation = torch.cat(
        (
            torch.cat((identity, rho * identity), dim=1),
            torch.cat((rho * identity, identity), dim=1),
        ),
        dim=0,
    )
    scale = torch.tensor(
        [sigma_position, sigma_position, sigma_velocity, sigma_velocity],
        device=device,
        dtype=dtype,
    )
    return correlation * scale[:, None] * scale[None, :]


def _seed(base_seed: int, example_id: int, spec: CorruptionSpec) -> int:
    payload = json.dumps(
        {"base_seed": base_seed, "example_id": example_id, "spec": asdict(spec)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def _generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _normal(shape: tuple[int, ...], reference: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, device=reference.device, dtype=reference.dtype, generator=generator)


def _velocity_from_sog(
    velocity: torch.Tensor, sigma_kn: float, generator: torch.Generator
) -> torch.Tensor:
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
    direction = velocity / speed.clamp_min(torch.finfo(velocity.dtype).eps)
    north = torch.zeros_like(direction)
    north[..., 1] = 1
    direction = torch.where(speed > 0, direction, north)
    noise = _normal(speed.shape, velocity, generator) * sigma_kn * KNOT_TO_MPS
    return direction * (speed + noise).clamp_min(0)


def _velocity_from_cog(
    velocity: torch.Tensor, sigma_deg: float, generator: torch.Generator
) -> torch.Tensor:
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    angle = torch.atan2(velocity[..., 0], velocity[..., 1])
    noise = _normal(angle.shape, velocity, generator) * math.radians(sigma_deg)
    angle = angle + noise
    return torch.stack((speed * torch.sin(angle), speed * torch.cos(angle)), dim=-1)


def apply_corruption(batch: ModelBatch, spec: CorruptionSpec, seed: int) -> CorruptedBatch:
    if batch.example_ids is None or batch.context_times is None:
        raise ValueError("corruption requires stable example ids and context times")
    observations = batch.observations.clone()
    masks = batch.observation_mask.clone()
    context_times = batch.context_times.clone()
    labels = torch.full(
        observations.shape[:2], -1, dtype=torch.int64, device=observations.device
    )
    for row, example_id in enumerate(batch.example_ids.tolist()):
        generator = _generator(observations.device, _seed(seed, example_id, spec))
        values = observations[row]
        if spec.family in {"none", "unperturbed"}:
            labels[row] = 0
        elif spec.family == "position":
            values[:, :2] += _normal((values.shape[0], 2), values, generator) * spec.position_sigma_m
            labels[row] = 1
        elif spec.family == "sog":
            values[:, 2:] = _velocity_from_sog(values[:, 2:], spec.sog_sigma_kn, generator)
            labels[row] = 2
        elif spec.family == "cog":
            values[:, 2:] = _velocity_from_cog(values[:, 2:], spec.cog_sigma_deg, generator)
            labels[row] = 2
        elif spec.family == "velocity":
            values[:, 2:] += _normal((values.shape[0], 2), values, generator) * spec.velocity_sigma_mps
            labels[row] = 2
        elif spec.family == "joint":
            covariance = joint_covariance(
                spec.rho,
                spec.position_sigma_m,
                spec.velocity_sigma_mps,
                device=values.device,
                dtype=values.dtype,
            )
            noise = _normal((values.shape[0], 4), values, generator) @ torch.linalg.cholesky(covariance).T
            values += noise
            labels[row] = 3
        elif spec.family == "timestamp":
            jitter = _normal((values.shape[0],), values, generator) * spec.time_sigma_s
            jittered = context_times[row] + jitter.round().to(context_times.dtype)
            order = torch.argsort(jittered, stable=True)
            context_times[row] = jittered[order]
            observations[row] = values[order]
            masks[row] = masks[row][order]
        elif spec.family == "random_dropout":
            keep = torch.rand(values.shape[0], device=values.device, generator=generator) >= spec.dropout_fraction
            masks[row, ~keep] = False
            observations[row, ~keep] = 0
        elif spec.family == "block_dropout":
            length = min(values.shape[0], max(1, round(values.shape[0] * spec.dropout_fraction)))
            start = int(torch.randint(values.shape[0] - length + 1, (), device=values.device, generator=generator))
            masks[row, start:start + length] = False
            observations[row, start:start + length] = 0
        else:
            raise ValueError(f"unsupported corruption family: {spec.family}")
    return CorruptedBatch(observations, masks, context_times, labels)
