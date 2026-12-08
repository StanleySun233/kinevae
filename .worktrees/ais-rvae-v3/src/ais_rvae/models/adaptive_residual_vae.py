from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal, StudentT
from torch.nn import functional as F

from ais_rvae.contracts import ModelBatch, Prediction


class AdaptiveResidualVAE(nn.Module):
    def __init__(
        self,
        history_dim: int = 128,
        latent_dim: int = 16,
        horizon: int = 30,
        innovation_scale: float = 30.0,
        beta: float = 0.01,
        center_samples: bool = False,
        point_weight: float = 0.0,
        deterministic_training_latent: bool = False,
        missing_scale: float | None = None,
        prediction_temperature: float = 1.0,
        latent_temperature_low_factor: float | None = None,
        latent_temperature_high_factor: float | None = None,
        latent_temperature_threshold: float = 0.0,
        latent_temperature_temperature: float = 1.0,
        heteroscedastic_scale: bool = False,
        innovation_scale_floor: float = 0.0,
        innovation_scale_slope: float = 0.0,
        likelihood_scale_multiplier: float = 1.0,
        velocity_innovation_slope: float = 0.0,
        likelihood_family: str = "gaussian",
        student_t_df: float = 4.0,
        student_t_df_low: float | None = None,
        student_t_df_high: float | None = None,
        student_t_df_threshold: float = 0.0,
        student_t_df_temperature: float = 1.0,
        innovation_calibration_low_factor: float = 1.0,
        innovation_calibration_high_factor: float = 1.0,
        innovation_calibration_threshold: float = 0.0,
        innovation_calibration_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.latent_dim = latent_dim
        self.beta = beta
        self.center_samples = center_samples
        self.point_weight = point_weight
        self.deterministic_training_latent = deterministic_training_latent
        self.missing_scale = missing_scale
        self.prediction_temperature = prediction_temperature
        if (latent_temperature_low_factor is None) != (latent_temperature_high_factor is None):
            raise ValueError("latent temperature factors must be specified together")
        if latent_temperature_low_factor is not None and (
            latent_temperature_low_factor <= 0 or latent_temperature_high_factor <= 0
        ):
            raise ValueError("latent temperature factors must be positive")
        if latent_temperature_temperature <= 0:
            raise ValueError("latent temperature temperature must be positive")
        self.latent_temperature_low_factor = latent_temperature_low_factor
        self.latent_temperature_high_factor = latent_temperature_high_factor
        self.latent_temperature_threshold = latent_temperature_threshold
        self.latent_temperature_temperature = latent_temperature_temperature
        self.heteroscedastic_scale = heteroscedastic_scale
        self.innovation_scale_floor = innovation_scale_floor
        self.innovation_scale_slope = innovation_scale_slope
        self.likelihood_scale_multiplier = likelihood_scale_multiplier
        self.velocity_innovation_slope = velocity_innovation_slope
        self.likelihood_family = likelihood_family
        self.student_t_df = student_t_df
        if (student_t_df_low is None) != (student_t_df_high is None):
            raise ValueError("student-t tail factors must be specified together")
        if student_t_df_low is not None and (
            student_t_df_low <= 0 or student_t_df_high <= 0
        ):
            raise ValueError("student-t tail factors must be positive")
        if student_t_df_temperature <= 0:
            raise ValueError("student-t tail temperature must be positive")
        self.student_t_df_low = student_t_df_low
        self.student_t_df_high = student_t_df_high
        self.student_t_df_threshold = student_t_df_threshold
        self.student_t_df_temperature = student_t_df_temperature
        if innovation_calibration_low_factor <= 0 or innovation_calibration_high_factor <= 0:
            raise ValueError("innovation calibration factors must be positive")
        if innovation_calibration_temperature <= 0:
            raise ValueError("innovation calibration temperature must be positive")
        self.innovation_calibration_low_factor = innovation_calibration_low_factor
        self.innovation_calibration_high_factor = innovation_calibration_high_factor
        self.innovation_calibration_threshold = innovation_calibration_threshold
        self.innovation_calibration_temperature = innovation_calibration_temperature
        self.innovation_scale = innovation_scale
        self.history_encoder = nn.GRU(9, history_dim, batch_first=True)
        self.future_encoder = nn.GRU(2, history_dim, batch_first=True)
        self.prior_head = nn.Linear(history_dim, 2 * latent_dim)
        self.recognition_head = nn.Linear(2 * history_dim, 2 * latent_dim)
        self.decoder_initial = nn.Linear(4 + latent_dim + history_dim, history_dim)
        self.decoder_cell = nn.GRUCell(1, history_dim)
        self.residual_increment = nn.Linear(history_dim, 2)
        nn.init.zeros_(self.residual_increment.weight)
        nn.init.zeros_(self.residual_increment.bias)
        self.residual_gate = nn.Linear(history_dim + 4, 1)
        nn.init.constant_(self.residual_gate.bias, -1.0)
        self.raw_likelihood_scale = nn.Parameter(
            torch.full((horizon, 2), math.log(math.expm1(10.0 - 1e-3)))
        )
        self.scale_head = nn.Linear(history_dim + 4, horizon * 2) if heteroscedastic_scale else None
        if self.scale_head is not None:
            nn.init.zeros_(self.scale_head.weight)
            with torch.no_grad():
                self.scale_head.bias.copy_(self.raw_likelihood_scale.reshape(-1))

    def adaptive_state(self, batch: ModelBatch) -> torch.Tensor:
        if batch.context_times is None:
            raise ValueError("adaptive residual model requires context times")
        observations = batch.observations.float()
        masks = batch.observation_mask
        state = observations[:, 0].clone()
        for step in range(1, batch.history_length):
            delta = (batch.context_times[:, step] - batch.context_times[:, step - 1]).to(state).clamp_min(0)
            predicted_position = state[:, :2] + delta[:, None] * state[:, 2:]
            residual = observations[:, step, :2] - predicted_position
            scale = observations.new_full((batch.batch_size,), self.innovation_scale)
            if self.missing_scale is not None:
                missing = (~masks[:, :, :]).any(dim=(1, 2))
                scale = torch.where(
                    missing,
                    observations.new_full((batch.batch_size,), self.missing_scale),
                    scale,
                )
            gain = 1 / (1 + torch.linalg.vector_norm(residual, dim=-1) / scale)
            position_valid = masks[:, step, :2].all(dim=-1)
            velocity_valid = masks[:, step, 2:].all(dim=-1)
            state[:, :2] = torch.where(
                position_valid[:, None],
                predicted_position + gain[:, None] * residual,
                predicted_position,
            )
            state[:, 2:] = torch.where(
                velocity_valid[:, None],
                gain[:, None] * observations[:, step, 2:] + (1 - gain[:, None]) * state[:, 2:],
                state[:, 2:],
            )
        return state

    def observation_innovation(self, batch: ModelBatch) -> torch.Tensor:
        if batch.context_times is None:
            raise ValueError("observation innovation requires context times")
        observations = batch.observations.float()
        masks = batch.observation_mask
        state = observations[:, 0].clone()
        total = observations.new_zeros(batch.batch_size)
        count = observations.new_zeros(batch.batch_size)
        for step in range(1, batch.history_length):
            delta = (batch.context_times[:, step] - batch.context_times[:, step - 1]).to(state).clamp_min(0)
            predicted_position = state[:, :2] + delta[:, None] * state[:, 2:]
            position_residual = observations[:, step, :2] - predicted_position
            velocity_residual = observations[:, step, 2:] - state[:, 2:]
            valid = masks[:, step].all(dim=-1)
            innovation = torch.sqrt(
                (position_residual / self.innovation_scale).square().sum(dim=-1)
                + (velocity_residual / 0.514444).square().sum(dim=-1)
            )
            total = total + torch.where(valid, innovation, torch.zeros_like(innovation))
            count = count + valid.to(total)
            scale = observations.new_full((batch.batch_size,), self.innovation_scale)
            if self.missing_scale is not None:
                missing = (~masks).any(dim=(1, 2))
                scale = torch.where(
                    missing,
                    observations.new_full((batch.batch_size,), self.missing_scale),
                    scale,
                )
            gain = 1 / (1 + torch.linalg.vector_norm(position_residual, dim=-1) / scale)
            position_valid = masks[:, step, :2].all(dim=-1)
            velocity_valid = masks[:, step, 2:].all(dim=-1)
            state[:, :2] = torch.where(
                position_valid[:, None],
                predicted_position + gain[:, None] * position_residual,
                predicted_position,
            )
            state[:, 2:] = torch.where(
                velocity_valid[:, None],
                gain[:, None] * observations[:, step, 2:] + (1 - gain[:, None]) * state[:, 2:],
                state[:, 2:],
            )
        return total / count.clamp_min(1)

    def velocity_innovation(self, batch: ModelBatch) -> torch.Tensor:
        if batch.context_times is None:
            raise ValueError("velocity innovation requires context times")
        observations = batch.observations.float()
        masks = batch.observation_mask
        state = observations[:, 0].clone()
        velocity_total = observations.new_zeros(batch.batch_size)
        position_total = observations.new_zeros(batch.batch_size)
        count = observations.new_zeros(batch.batch_size)
        for step in range(1, batch.history_length):
            delta = (batch.context_times[:, step] - batch.context_times[:, step - 1]).to(state).clamp_min(0)
            predicted_position = state[:, :2] + delta[:, None] * state[:, 2:]
            position_residual = observations[:, step, :2] - predicted_position
            velocity_residual = observations[:, step, 2:] - state[:, 2:]
            valid = masks[:, step].all(dim=-1)
            velocity_total = velocity_total + torch.where(
                valid,
                torch.linalg.vector_norm(velocity_residual, dim=-1) / 0.514444,
                torch.zeros_like(velocity_total),
            )
            position_total = position_total + torch.where(
                valid,
                torch.linalg.vector_norm(position_residual, dim=-1) / self.innovation_scale,
                torch.zeros_like(position_total),
            )
            count = count + valid.to(count)
            gain = 1 / (1 + torch.linalg.vector_norm(position_residual, dim=-1) / self.innovation_scale)
            position_valid = masks[:, step, :2].all(dim=-1)
            velocity_valid = masks[:, step, 2:].all(dim=-1)
            state[:, :2] = torch.where(
                position_valid[:, None],
                predicted_position + gain[:, None] * position_residual,
                predicted_position,
            )
            state[:, 2:] = torch.where(
                velocity_valid[:, None],
                gain[:, None] * observations[:, step, 2:] + (1 - gain[:, None]) * state[:, 2:],
                state[:, 2:],
            )
        velocity = velocity_total / count.clamp_min(1)
        position = position_total / count.clamp_min(1)
        return velocity / (1 + position)

    def innovation_calibration_factor(self, observation_innovation: torch.Tensor) -> torch.Tensor:
        return self.innovation_calibration_low_factor + (
            self.innovation_calibration_high_factor - self.innovation_calibration_low_factor
        ) * torch.sigmoid(
            (observation_innovation - self.innovation_calibration_threshold)
            / self.innovation_calibration_temperature
        )

    def student_t_degrees_of_freedom(
        self, observation_innovation: torch.Tensor
    ) -> float | torch.Tensor:
        if self.student_t_df_low is None or self.student_t_df_high is None:
            return self.student_t_df
        return self.student_t_df_low + (
            self.student_t_df_high - self.student_t_df_low
        ) * torch.sigmoid(
            (observation_innovation - self.student_t_df_threshold)
            / self.student_t_df_temperature
        )

    def latent_temperature_factor(self, observation_innovation: torch.Tensor) -> torch.Tensor:
        if self.latent_temperature_low_factor is None or self.latent_temperature_high_factor is None:
            return torch.ones_like(observation_innovation)
        return self.latent_temperature_low_factor + (
            self.latent_temperature_high_factor - self.latent_temperature_low_factor
        ) * torch.sigmoid(
            (observation_innovation - self.latent_temperature_threshold)
            / self.latent_temperature_temperature
        )

    def _query_offsets(self, batch: ModelBatch) -> torch.Tensor:
        if batch.query_offsets is not None:
            offsets = batch.query_offsets.to(batch.observations)
            return offsets[None].expand(batch.batch_size, -1) if offsets.ndim == 1 else offsets
        return torch.arange(
            1, self.horizon + 1, device=batch.observations.device, dtype=batch.observations.dtype
        )[None].expand(batch.batch_size, -1) * 10

    def _base(self, batch: ModelBatch, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.adaptive_state(batch) if state is None else state
        offsets = self._query_offsets(batch)
        base = state[:, None, :2] + offsets[..., None] * state[:, None, 2:]
        return state, base

    def _representation(self, batch: ModelBatch) -> torch.Tensor:
        observations = torch.where(
            batch.observation_mask, batch.observations, torch.zeros_like(batch.observations)
        )
        delta = torch.zeros_like(batch.context_times, dtype=observations.dtype)
        if batch.context_times is not None and batch.history_length > 1:
            delta[:, 1:] = (
                batch.context_times[:, 1:] - batch.context_times[:, :-1]
            ).to(observations.dtype)
        features = torch.cat(
            (observations, batch.observation_mask.to(observations.dtype), (delta / 10).unsqueeze(-1)),
            dim=-1,
        )
        _, hidden = self.history_encoder(features)
        return hidden[-1]

    def prior(self, representation: torch.Tensor) -> Normal:
        location, raw_scale = self.prior_head(representation).chunk(2, dim=-1)
        return Normal(location, F.softplus(raw_scale) + 1e-3)

    def recognition(
        self,
        representation: torch.Tensor,
        residual_targets: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> Normal:
        encoded = torch.where(target_mask[..., None], residual_targets, torch.zeros_like(residual_targets))
        _, hidden = self.future_encoder(encoded)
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
        hidden = torch.tanh(
            self.decoder_initial(torch.cat((state, latent, representation[:, None].expand(-1, samples, -1)), dim=-1))
        ).reshape(batch * samples, -1)
        gate = torch.sigmoid(
            self.residual_gate(torch.cat((representation, state[:, 0]), dim=-1))
        )[:, None].expand(-1, samples, -1).reshape(batch * samples, 1)
        residual_velocity = state.new_zeros(batch * samples, 2)
        residual_position = state.new_zeros(batch * samples, 2)
        previous_offset = query_offsets.new_zeros(batch)
        scale = query_offsets[:, -1:].clamp_min(1)
        trajectories = []
        for step in range(self.horizon):
            decoder_input = (query_offsets[:, step:step + 1] / scale)
            decoder_input = decoder_input[:, None].expand(-1, samples, -1).reshape(batch * samples, 1)
            hidden = self.decoder_cell(decoder_input, hidden)
            residual_velocity = residual_velocity + self.residual_increment(hidden)
            delta = (query_offsets[:, step] - previous_offset)[:, None].expand(-1, samples).reshape(-1, 1)
            residual_position = residual_position + delta * residual_velocity
            trajectories.append(residual_position * gate)
            previous_offset = query_offsets[:, step]
        return torch.stack(trajectories, dim=1).reshape(batch, samples, self.horizon, 2)

    def likelihood_scale(
        self,
        representation: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        observation_innovation: torch.Tensor | None = None,
        velocity_innovation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.scale_head is None or representation is None or state is None:
            return F.softplus(self.raw_likelihood_scale) + 1e-3
        raw_scale = self.scale_head(torch.cat((representation, state), dim=-1)).reshape(
            representation.shape[0], self.horizon, 2
        )
        scale = F.softplus(raw_scale) + 1e-3
        if observation_innovation is not None and (
            self.innovation_scale_floor > 0 or self.innovation_scale_slope > 0
        ):
            floor = self.innovation_scale_floor + self.innovation_scale_slope * observation_innovation
            if velocity_innovation is not None and self.velocity_innovation_slope > 0:
                floor = floor + self.velocity_innovation_slope * velocity_innovation
            scale = torch.maximum(scale, floor[:, None, None])
        scale = scale * self.likelihood_scale_multiplier
        if observation_innovation is not None and (
            self.innovation_calibration_low_factor != 1.0
            or self.innovation_calibration_high_factor != 1.0
        ):
            scale = scale * self.innovation_calibration_factor(observation_innovation)[:, None, None]
        return scale

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        state, base = self._base(batch)
        representation = self._representation(batch)
        observation_innovation = self.observation_innovation(batch)
        velocity_innovation = self.velocity_innovation(batch)
        prior = self.prior(representation)
        degrees_of_freedom = self.student_t_degrees_of_freedom(observation_innovation)
        latent_temperature = self.latent_temperature_factor(observation_innovation)
        latent_scale = prior.scale[:, None] * self.prediction_temperature * latent_temperature[:, None, None]
        latent = prior.loc[:, None] + latent_scale * torch.randn(
            batch.batch_size,
            samples,
            self.latent_dim,
            device=prior.loc.device,
            dtype=prior.loc.dtype,
        )
        state_samples = state[:, None].expand(-1, samples, -1)
        residual = self.decode(state_samples, latent, representation, self._query_offsets(batch))
        if self.center_samples:
            residual = residual - residual.mean(dim=1, keepdim=True)
        means = base[:, None] + residual
        scale = self.likelihood_scale(representation, state, observation_innovation, velocity_innovation)
        scale_samples = scale[None, None] if scale.ndim == 2 else scale[:, None]
        if self.likelihood_family == "student_t":
            distribution_df = (
                degrees_of_freedom[:, None, None, None]
                if isinstance(degrees_of_freedom, torch.Tensor)
                else degrees_of_freedom
            )
            draws = StudentT(distribution_df, means, scale_samples).rsample()
        else:
            draws = means + torch.randn_like(means) * scale_samples
        reported_scale = scale_samples.expand(-1, samples, -1, -1) if scale.ndim == 3 else scale
        return Prediction(
            component_means=means,
            samples=draws,
            likelihood_scale=reported_scale,
            motion_loc=prior.loc,
            motion_scale=prior.scale,
            state_samples=state_samples,
            likelihood_family=self.likelihood_family,
            likelihood_degrees_of_freedom=degrees_of_freedom,
        )

    def loss(
        self,
        batch: ModelBatch,
        quality_labels: torch.Tensor | None = None,
        paired_batch: ModelBatch | None = None,
    ) -> dict[str, torch.Tensor]:
        state, base = self._base(batch)
        representation = self._representation(batch)
        observation_innovation = self.observation_innovation(batch)
        velocity_innovation = self.velocity_innovation(batch)
        prior = self.prior(representation)
        residual_targets = batch.targets - base
        recognition = self.recognition(representation, residual_targets, batch.target_mask)
        degrees_of_freedom = self.student_t_degrees_of_freedom(observation_innovation)
        latent_temperature = self.latent_temperature_factor(observation_innovation)
        tempered_prior = Normal(
            prior.loc,
            prior.scale * latent_temperature[:, None],
        )
        tempered_recognition = Normal(
            recognition.loc,
            recognition.scale * latent_temperature[:, None],
        )
        latent = (
            tempered_recognition.loc[:, None]
            if self.deterministic_training_latent
            else tempered_recognition.rsample()[:, None]
        )
        residual = self.decode(state[:, None], latent, representation, self._query_offsets(batch))[:, 0]
        if self.center_samples and self.latent_dim == 0:
            residual = torch.zeros_like(residual)
        mean = base + residual
        scale = self.likelihood_scale(representation, state, observation_innovation, velocity_innovation)
        if self.likelihood_family == "student_t":
            distribution_df = (
                degrees_of_freedom[:, None, None]
                if isinstance(degrees_of_freedom, torch.Tensor)
                else degrees_of_freedom
            )
            per_coordinate = -StudentT(distribution_df, mean, scale).log_prob(batch.targets)
        else:
            per_coordinate = 0.5 * ((batch.targets - mean) / scale).square()
            per_coordinate = per_coordinate + torch.log(scale) + 0.5 * math.log(2 * math.pi)
        predictive = per_coordinate.sum(dim=-1)[batch.target_mask].mean()
        point_error = torch.linalg.vector_norm(mean - batch.targets, dim=-1)[batch.target_mask].mean()
        latent_kl = torch.distributions.kl_divergence(
            tempered_recognition, tempered_prior
        ).sum(dim=-1).mean()
        counterfactual = predictive.new_zeros(())
        if paired_batch is not None:
            paired_state, paired_base = self._base(paired_batch)
            paired_representation = self._representation(paired_batch)
            paired_prior = self.prior(paired_representation)
            counterfactual = 0.5 * (
                torch.distributions.kl_divergence(prior, paired_prior)
                + torch.distributions.kl_divergence(paired_prior, prior)
            ).sum(dim=-1).mean()
        total = predictive + self.beta * latent_kl + counterfactual + self.point_weight * point_error
        return {
            "total": total,
            "predictive": predictive,
            "latent_kl": latent_kl,
            "counterfactual": counterfactual,
            "point_error": point_error,
        }
