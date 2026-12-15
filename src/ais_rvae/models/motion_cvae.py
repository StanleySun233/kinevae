from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as F

from ais_rvae.contracts import FilterOutput


class MotionCVAE(nn.Module):
    def __init__(self, history_dim: int = 128, latent_dim: int = 16, horizon: int = 30) -> None:
        super().__init__()
        self.history_dim = history_dim
        self.latent_dim = latent_dim
        self.horizon = horizon
        self.history_encoder = nn.GRU(14, history_dim, batch_first=True)
        self.future_encoder = nn.GRU(2, history_dim, batch_first=True)
        self.prior_head = nn.Linear(history_dim, 2 * latent_dim)
        self.recognition_head = nn.Linear(2 * history_dim, 2 * latent_dim)
        self.decoder_initial = nn.Linear(4 + latent_dim + history_dim, history_dim)
        self.decoder_cell = nn.GRUCell(1, history_dim)
        self.velocity_increment = nn.Linear(history_dim, 2)
        self.raw_likelihood_scale = nn.Parameter(
            torch.full((horizon, 2), math.log(math.expm1(10.0 - 1e-3)))
        )

    def encode_history(self, filtered: FilterOutput) -> torch.Tensor:
        row, column = torch.tril_indices(4, 4, device=filtered.means.device)
        covariance = filtered.covariances[..., row, column]
        features = torch.cat((filtered.means, covariance), dim=-1)
        _, hidden = self.history_encoder(features)
        return hidden[-1]

    def prior(self, representation: torch.Tensor) -> Normal:
        location, raw_scale = self.prior_head(representation).chunk(2, dim=-1)
        return Normal(location, F.softplus(raw_scale) + 1e-3)

    def recognition(
        self,
        representation: torch.Tensor,
        targets: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> Normal:
        encoded_targets = torch.where(target_mask[..., None], targets, torch.zeros_like(targets))
        _, hidden = self.future_encoder(encoded_targets)
        location, raw_scale = self.recognition_head(
            torch.cat((representation, hidden[-1]), dim=-1)
        ).chunk(2, dim=-1)
        return Normal(location, F.softplus(raw_scale) + 1e-3)

    def decode(
        self,
        state: torch.Tensor,
        latent: torch.Tensor,
        representation: torch.Tensor,
        query_offsets: torch.Tensor,
    ) -> torch.Tensor:
        batch, samples, _ = state.shape
        if query_offsets.ndim == 1:
            query_offsets = query_offsets[None].expand(batch, -1)
        if query_offsets.shape != (batch, self.horizon):
            raise ValueError("query offsets must match batch and configured horizon")
        expanded_representation = representation[:, None].expand(-1, samples, -1)
        hidden = torch.tanh(
            self.decoder_initial(torch.cat((state, latent, expanded_representation), dim=-1))
        ).reshape(batch * samples, self.history_dim)
        position = state[..., :2]
        velocity = state[..., 2:]
        previous_offset = query_offsets.new_zeros(batch)
        scale = query_offsets[:, -1:].clamp_min(1)
        trajectories = []
        for step in range(self.horizon):
            decoder_input = (query_offsets[:, step:step + 1] / scale)
            decoder_input = decoder_input[:, None].expand(-1, samples, -1).reshape(batch * samples, 1)
            hidden = self.decoder_cell(decoder_input, hidden)
            velocity = velocity + self.velocity_increment(hidden).reshape(batch, samples, 2)
            delta = (query_offsets[:, step] - previous_offset)[:, None, None]
            position = position + delta * velocity
            trajectories.append(position)
            previous_offset = query_offsets[:, step]
        return torch.stack(trajectories, dim=2)

    def likelihood_scale(self) -> torch.Tensor:
        return F.softplus(self.raw_likelihood_scale) + 1e-3

    @staticmethod
    def kl(recognition: Normal, prior: Normal) -> torch.Tensor:
        return kl_divergence(recognition, prior).sum(dim=-1).mean()

    @staticmethod
    def symmetric_kl(first: Normal, second: Normal) -> torch.Tensor:
        forward = kl_divergence(first, second).sum(dim=-1)
        backward = kl_divergence(second, first).sum(dim=-1)
        return 0.5 * (forward + backward).mean()
