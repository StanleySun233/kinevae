from __future__ import annotations

import math
from dataclasses import fields, replace

import torch

from ais_rvae.contracts import ModelBatch
from ais_rvae.data.corruptions import CorruptionSpec, apply_corruption


def _number(value: float) -> str:
    return f"{value:g}"


def corruption_conditions(
    corruptions: dict,
    stage: str,
) -> dict[str, CorruptionSpec]:
    conditions = {}
    for value in corruptions["position_sigma_m"][stage]:
        conditions[f"position_{_number(value)}m"] = CorruptionSpec(
            family="position", position_sigma_m=value
        )
    for value in corruptions["sog_sigma_kn"][stage]:
        conditions[f"sog_{_number(value)}kn"] = CorruptionSpec(
            family="sog", sog_sigma_kn=value
        )
    for value in corruptions["cog_sigma_deg"][stage]:
        conditions[f"cog_{_number(value)}deg"] = CorruptionSpec(
            family="cog", cog_sigma_deg=value
        )
    for value in corruptions["timestamp_jitter_sigma_s"][stage]:
        conditions[f"timestamp_{_number(value)}s"] = CorruptionSpec(
            family="timestamp", time_sigma_s=value
        )
    for value in corruptions["dropout_fraction"][stage]:
        conditions[f"random_dropout_{_number(value)}"] = CorruptionSpec(
            family="random_dropout", dropout_fraction=value
        )
        conditions[f"block_dropout_{_number(value)}"] = CorruptionSpec(
            family="block_dropout", dropout_fraction=value
        )
    joint = corruptions["joint_position_velocity"]
    pairs = (
        joint["train_scale_pairs_m_and_m_per_s"]
        if stage == "train"
        else joint["unseen_test_scale_pairs_m_and_m_per_s"]
    )
    correlations = (
        [joint["train_rho"]]
        if stage == "train"
        else [joint["negative_control_rho"], *joint["test_rho"]]
    )
    for position, velocity in pairs:
        for rho in correlations:
            name = (
                f"joint_{_number(position)}m_{_number(velocity)}mps_"
                f"rho{_number(rho)}"
            )
            conditions[name] = CorruptionSpec(
                family="joint",
                position_sigma_m=position,
                velocity_sigma_mps=velocity,
                rho=rho,
            )
    return conditions


def apply_condition(batch: ModelBatch, spec: CorruptionSpec, seed: int) -> ModelBatch:
    corrupted = apply_corruption(batch, spec, seed)
    return replace(
        batch,
        observations=corrupted.observations,
        observation_mask=corrupted.observation_mask,
        context_times=corrupted.context_times,
        quality_labels=corrupted.quality_labels,
    )


def natural_regime_mask(
    batch: ModelBatch,
    regime: str,
    low_speed_mps: float = 0.514444,
    turning_degrees: float = 10.0,
) -> torch.Tensor:
    if regime == "observed_gap":
        return (batch.context_times[:, 1:] - batch.context_times[:, :-1] > 10).any(dim=1)
    if regime == "missing_channel":
        return (~batch.observation_mask).any(dim=(1, 2))
    velocity = batch.observations[..., 2:]
    speed = torch.linalg.vector_norm(velocity[:, -1], dim=-1)
    if regime == "low_speed":
        return speed < low_speed_mps
    if regime == "turning":
        previous = velocity[:, -2]
        current = velocity[:, -1]
        denominator = torch.linalg.vector_norm(previous, dim=-1) * speed
        cosine = (previous * current).sum(dim=-1) / denominator.clamp_min(1e-8)
        return (cosine < math.cos(math.radians(turning_degrees))) & (
            denominator > 0
        )
    raise ValueError(f"unknown natural regime: {regime}")


def select_batch(batch: ModelBatch, mask: torch.Tensor) -> ModelBatch:
    values = {}
    for field in fields(batch):
        value = getattr(batch, field.name)
        if torch.is_tensor(value):
            if field.name == "query_offsets" and value.ndim == 1:
                values[field.name] = value
            else:
                values[field.name] = value[mask]
        else:
            values[field.name] = value
    return ModelBatch(**values)
