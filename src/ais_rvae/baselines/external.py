from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ais_rvae.baselines.matched import ModelConfig, RawMotionPredictor
from ais_rvae.contracts import ModelBatch, Prediction


class KalmanGRUMode(RawMotionPredictor):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config, variational=True)
        self.transition = nn.Parameter(torch.eye(4))
        self.log_process_scale = nn.Parameter(torch.full((4,), -1.0))
        self.log_measurement_scale = nn.Parameter(torch.full((4,), -1.0))

    def _representation(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor]:
        masked = torch.where(batch.observation_mask, batch.observations, torch.zeros_like(batch.observations))
        features = torch.cat((masked, batch.observation_mask.to(masked.dtype)), dim=-1)
        encoded, hidden = self.encoder(features)
        state = masked[:, 0]
        variance = torch.ones_like(state)
        process = F.softplus(self.log_process_scale) + 1e-3
        measurement = F.softplus(self.log_measurement_scale) + 1e-3
        for step in range(1, batch.history_length):
            predicted = state @ self.transition.T
            predicted_variance = variance @ self.transition.square().T + process.square()
            valid = batch.observation_mask[:, step].to(predicted.dtype)
            noise = measurement.square() / valid.clamp_min(0.1)
            gain = predicted_variance / (predicted_variance + noise)
            state = predicted + gain * (masked[:, step] - predicted)
            variance = (1 - gain) * predicted_variance
        return hidden[-1], state


class MultipleVariationalKalmanGRU(nn.Module):
    comparison_status = "protocol_adaptation"

    def __init__(self, config: ModelConfig, modes: int = 3) -> None:
        super().__init__()
        self.models = nn.ModuleList(KalmanGRUMode(config) for _ in range(modes))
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
        component_means = torch.cat([prediction.component_means for prediction in predictions], dim=1)
        component_scales = torch.cat(
            [
                prediction.likelihood_scale[None, None].expand(batch.batch_size, samples, -1, -1)
                for prediction in predictions
            ],
            dim=1,
        )
        component_logits = torch.log(weights.clamp_min(1e-8))[:, :, None].expand(-1, -1, samples)
        component_logits = component_logits.reshape(batch.batch_size, self.modes * samples) - math.log(samples)
        return Prediction(
            component_means,
            selected_draws,
            likelihood_scale=component_scales,
            component_logits=component_logits,
            likelihood_family="gaussian",
        )

    def loss(self, batch: ModelBatch, quality_labels=None, paired_batch=None) -> dict[str, torch.Tensor]:
        losses = [model.loss(batch) for model in self.models]
        weights = self._mode_weights(batch)
        mode_losses = torch.stack([loss["per_sample"] for loss in losses], dim=1)
        predictive = (weights * mode_losses).sum(dim=-1).mean()
        return {"total": predictive, "predictive": predictive}
