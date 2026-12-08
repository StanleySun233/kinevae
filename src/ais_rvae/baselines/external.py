from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from ais_rvae.baselines.matched import ModelConfig, RawMotionPredictor
from ais_rvae.contracts import ModelBatch, Prediction


class NATRAAdapter(RawMotionPredictor):
    comparison_status = "protocol_adaptation"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config, variational=True)


class K2VAEAdapter(nn.Module):
    comparison_status = "method_reimplementation"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.horizon = config.horizon
        self.latent_dim = config.latent_dim
        self.encoder = nn.GRU(8, config.history_dim, batch_first=True)
        self.latent_head = nn.Linear(config.history_dim, 2 * config.latent_dim)
        self.koopman = nn.Linear(config.latent_dim, config.latent_dim, bias=False)
        self.decoder = nn.Linear(config.latent_dim, 2)
        self.raw_scale = nn.Parameter(torch.full((config.horizon, 2), -1.5))

    def _prior(self, batch: ModelBatch) -> Normal:
        masked = torch.where(batch.observation_mask, batch.observations, torch.zeros_like(batch.observations))
        features = torch.cat((masked, batch.observation_mask.to(masked.dtype)), dim=-1)
        _, hidden = self.encoder(features)
        location, raw_scale = self.latent_head(hidden[-1]).chunk(2, dim=-1)
        return Normal(location, F.softplus(raw_scale) + 1e-3)

    def _offsets(self, batch: ModelBatch) -> torch.Tensor:
        if batch.query_offsets is not None:
            offsets = batch.query_offsets.to(batch.observations)
            return offsets[None].expand(batch.batch_size, -1) if offsets.ndim == 1 else offsets
        return torch.arange(1, self.horizon + 1, device=batch.observations.device, dtype=batch.observations.dtype)[None].expand(batch.batch_size, -1) * 10

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        prior = self._prior(batch)
        latent = prior.rsample((samples,)).permute(1, 0, 2)
        states = []
        state = latent
        for _ in range(self.horizon):
            state = self.koopman(state)
            states.append(self.decoder(state))
        means = torch.stack(states, dim=2)
        scale = F.softplus(self.raw_scale) + 1e-3
        draws = means + torch.randn_like(means) * scale[None, None]
        return Prediction(means, draws, likelihood_scale=scale, motion_loc=prior.loc, motion_scale=prior.scale, likelihood_family="gaussian")

    def loss(self, batch: ModelBatch, quality_labels=None, paired_batch=None) -> dict[str, torch.Tensor]:
        prior = self._prior(batch)
        latent = prior.rsample()
        state = latent
        means = []
        for _ in range(self.horizon):
            state = self.koopman(state)
            means.append(self.decoder(state))
        mean = torch.stack(means, dim=1)
        scale = F.softplus(self.raw_scale) + 1e-3
        predictive = (0.5 * ((batch.targets - mean) / scale).square() + torch.log(scale))[batch.target_mask].mean()
        return {"total": predictive, "predictive": predictive}


class MultipleVariationalKalmanGRU(nn.Module):
    comparison_status = "method_reimplementation"

    def __init__(self, config: ModelConfig, modes: int = 3) -> None:
        super().__init__()
        self.models = nn.ModuleList(
            RawMotionPredictor(config, variational=True) for _ in range(modes)
        )
        self.mode_head = nn.Linear(config.history_dim, modes)
        self.modes = modes

    def _mode_weights(self, batch: ModelBatch) -> torch.Tensor:
        masked = torch.where(batch.observation_mask, batch.observations, torch.zeros_like(batch.observations))
        features = torch.cat((masked, batch.observation_mask.to(masked.dtype)), dim=-1)
        _, hidden = self.models[0].encoder(features)
        return torch.softmax(self.mode_head(hidden[-1]), dim=-1)

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        weights = self._mode_weights(batch)
        predictions = [model(batch, samples=samples) for model in self.models]
        means = torch.stack([prediction.component_means for prediction in predictions], dim=1)
        draws = torch.stack([prediction.predictive_samples for prediction in predictions], dim=1)
        choices = torch.distributions.Categorical(probs=weights).sample((samples,)).T
        choice_index = choices[:, None, :, None, None].expand(
            batch.batch_size, 1, samples, means.shape[-2], means.shape[-1]
        )
        selected_means = means.gather(1, choice_index).squeeze(1)
        selected_draws = draws.gather(1, choice_index).squeeze(1)
        return Prediction(selected_means, selected_draws, likelihood_scale=predictions[0].likelihood_scale, likelihood_family="gaussian")

    def loss(self, batch: ModelBatch, quality_labels=None, paired_batch=None) -> dict[str, torch.Tensor]:
        losses = [model.loss(batch) for model in self.models]
        predictive = torch.stack([loss["predictive"] for loss in losses]).mean()
        return {"total": predictive, "predictive": predictive}


def build_external(name: str, config: ModelConfig) -> nn.Module:
    if name == "natra":
        return NATRAAdapter(config)
    if name == "k2vae":
        return K2VAEAdapter(config)
    if name == "mv_kalman_gru":
        return MultipleVariationalKalmanGRU(config)
    raise ValueError(f"unknown external baseline: {name}")
