from __future__ import annotations

import torch
from torch import nn

from ais_rvae.contracts import ModelBatch, Prediction


def _query_offsets(batch: ModelBatch, horizon: int) -> torch.Tensor:
    if batch.query_offsets is not None:
        offsets = batch.query_offsets.to(batch.observations)
        return offsets[None].expand(batch.batch_size, -1) if offsets.ndim == 1 else offsets
    return torch.arange(
        1, horizon + 1, device=batch.observations.device, dtype=batch.observations.dtype
    )[None].expand(batch.batch_size, -1) * 10


class ConstantVelocity(nn.Module):
    def __init__(self, horizon: int = 30, scale_m: float = 10.0) -> None:
        super().__init__()
        self.horizon = horizon
        self.register_buffer("scale", torch.full((horizon, 2), scale_m))

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        state = batch.observations[:, -1]
        offsets = _query_offsets(batch, self.horizon)
        mean = state[:, None, :2] + offsets[..., None] * state[:, None, 2:]
        means = mean[:, None].expand(-1, samples, -1, -1)
        draws = means + torch.randn_like(means) * self.scale[None, None]
        return Prediction(means, draws, likelihood_scale=self.scale, likelihood_family="gaussian")


class AdaptiveFilter(ConstantVelocity):
    def __init__(self, horizon: int = 30, scale_m: float = 10.0, innovation_scale: float = 30.0) -> None:
        super().__init__(horizon, scale_m)
        self.innovation_scale = innovation_scale

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        if batch.context_times is None:
            raise ValueError("adaptive filter requires context times")
        state = batch.observations[:, 0].clone()
        for step in range(1, batch.history_length):
            delta = (batch.context_times[:, step] - batch.context_times[:, step - 1]).to(state).clamp_min(0)
            predicted_position = state[:, :2] + delta[:, None] * state[:, 2:]
            residual = batch.observations[:, step, :2] - predicted_position
            gain = 1 / (1 + torch.linalg.vector_norm(residual, dim=-1) / self.innovation_scale)
            position_valid = batch.observation_mask[:, step, :2].all(dim=-1)
            velocity_valid = batch.observation_mask[:, step, 2:].all(dim=-1)
            state[:, :2] = torch.where(
                position_valid[:, None],
                predicted_position + gain[:, None] * residual,
                predicted_position,
            )
            state[:, 2:] = torch.where(
                velocity_valid[:, None],
                gain[:, None] * batch.observations[:, step, 2:] + (1 - gain[:, None]) * state[:, 2:],
                state[:, 2:],
            )
        offsets = _query_offsets(batch, self.horizon)
        mean = state[:, None, :2] + offsets[..., None] * state[:, None, 2:]
        means = mean[:, None].expand(-1, samples, -1, -1)
        draws = means + torch.randn_like(means) * self.scale[None, None]
        return Prediction(means, draws, likelihood_scale=self.scale, likelihood_family="gaussian")
