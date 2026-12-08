from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Categorical, MultivariateNormal

from ais_rvae.contracts import FilterOutput, ModelBatch, Prediction
from ais_rvae.models.motion_cvae import MotionCVAE
from ais_rvae.models.quality_filter import QualityStateFilter


class AISRVAE(nn.Module):
    def __init__(
        self,
        history_dim: int = 128,
        latent_dim: int = 16,
        horizon: int = 30,
        filter_hidden_size: int = 64,
        acceleration_scale: float = 0.1,
        beta: float = 0.1,
        observation_weight: float = 0.1,
        quality_weight: float = 1.0,
        counterfactual_weight: float = 1.0,
        oracle_quality: bool = False,
        full_measurement_covariance: bool = True,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.beta = beta
        self.observation_weight = observation_weight
        self.quality_weight = quality_weight
        self.counterfactual_weight = counterfactual_weight
        self.oracle_quality = oracle_quality
        self.quality_filter = QualityStateFilter(
            filter_hidden_size,
            acceleration_scale,
            full_covariance=full_measurement_covariance,
        )
        self.motion = MotionCVAE(history_dim, latent_dim, horizon)

    def _filter(self, batch: ModelBatch) -> FilterOutput:
        if batch.context_times is None:
            raise ValueError("AIS-RVAE requires context times")
        return self.quality_filter(
            batch.observations,
            batch.context_times,
            batch.observation_mask,
            batch.quality_labels if self.oracle_quality else None,
        )

    def _query_offsets(self, batch: ModelBatch) -> torch.Tensor:
        if batch.query_offsets is not None:
            return batch.query_offsets.to(batch.observations)
        return torch.arange(
            1,
            self.horizon + 1,
            device=batch.observations.device,
            dtype=batch.observations.dtype,
        ) * 10

    @staticmethod
    def _state_samples(filtered: FilterOutput, samples: int) -> torch.Tensor:
        if filtered.component_means is None or filtered.component_covariances is None:
            raise ValueError("state sampling requires retained quality components")
        weights = filtered.responsibilities[:, -1]
        means = filtered.component_means[:, -1]
        covariances = filtered.component_covariances[:, -1]
        modes = Categorical(probs=weights).sample((samples,)).T
        mean_index = modes[..., None].expand(-1, -1, means.shape[-1])
        covariance_index = modes[..., None, None].expand(
            -1, -1, covariances.shape[-2], covariances.shape[-1]
        )
        selected_mean = means.gather(1, mean_index)
        selected_covariance = covariances.gather(1, covariance_index)
        identity = torch.eye(4, device=means.device, dtype=means.dtype)
        return MultivariateNormal(
            selected_mean,
            covariance_matrix=selected_covariance + 1e-5 * identity,
        ).rsample()

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        filtered = self._filter(batch)
        representation = self.motion.encode_history(filtered)
        prior = self.motion.prior(representation)
        latent = prior.rsample((samples,)).permute(1, 0, 2)
        state = self._state_samples(filtered, samples)
        means = self.motion.decode(state, latent, representation, self._query_offsets(batch))
        scale = self.motion.likelihood_scale()
        predictive = means + torch.randn_like(means) * scale[None, None]
        return Prediction(
            component_means=means,
            samples=predictive,
            likelihood_scale=scale,
            filter_output=filtered,
            motion_loc=prior.loc,
            motion_scale=prior.scale,
            state_samples=state,
            likelihood_family="gaussian",
        )

    def _predictive_loss(
        self,
        mean: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.motion.likelihood_scale()
        value = 0.5 * ((target - mean) / scale).square()
        value = value + torch.log(scale) + 0.5 * math.log(2 * math.pi)
        per_point = value.sum(dim=-1)
        return per_point[mask].mean()

    @staticmethod
    def _observation_loss(filtered: FilterOutput) -> torch.Tensor:
        if filtered.mode_logits is None or filtered.log_evidence is None:
            raise ValueError("observation loss requires mode logits and evidence")
        log_prior = torch.log_softmax(filtered.mode_logits, dim=-1)
        return -torch.logsumexp(log_prior + filtered.log_evidence, dim=-1).mean()

    @staticmethod
    def _quality_loss(filtered: FilterOutput, labels: torch.Tensor | None) -> torch.Tensor:
        if labels is None:
            return filtered.responsibilities.sum() * 0
        valid = labels >= 0
        if not valid.any():
            return filtered.responsibilities.sum() * 0
        selected = filtered.responsibilities.gather(-1, labels.clamp_min(0)[..., None]).squeeze(-1)
        return -torch.log(selected[valid].clamp_min(1e-8)).mean()

    def loss(
        self,
        batch: ModelBatch,
        quality_labels: torch.Tensor | None = None,
        paired_batch: ModelBatch | None = None,
    ) -> dict[str, torch.Tensor | FilterOutput | torch.distributions.Normal]:
        filtered = self._filter(batch)
        representation = self.motion.encode_history(filtered)
        prior = self.motion.prior(representation)
        recognition = self.motion.recognition(representation, batch.targets, batch.target_mask)
        latent = recognition.rsample()[:, None]
        state = filtered.means[:, -1:, :]
        mean = self.motion.decode(
            state, latent, representation, self._query_offsets(batch)
        )[:, 0]
        predictive = self._predictive_loss(mean, batch.targets, batch.target_mask)
        latent_kl = self.motion.kl(recognition, prior)
        observation = self._observation_loss(filtered)
        quality = self._quality_loss(filtered, quality_labels)
        counterfactual = predictive.new_zeros(())
        if paired_batch is not None:
            paired_filtered = self._filter(paired_batch)
            paired_representation = self.motion.encode_history(paired_filtered)
            paired_prior = self.motion.prior(paired_representation)
            counterfactual = self.motion.symmetric_kl(prior, paired_prior)
        total = (
            predictive
            + self.beta * latent_kl
            + self.observation_weight * observation
            + self.quality_weight * quality
            + self.counterfactual_weight * counterfactual
        )
        return {
            "total": total,
            "predictive": predictive,
            "latent_kl": latent_kl,
            "observation": observation,
            "quality": quality,
            "counterfactual": counterfactual,
            "filter_output": filtered,
            "motion_prior": prior,
            "recognition": recognition,
        }

    def latent_diagnostics(
        self,
        batch: ModelBatch,
        samples: int = 20,
        active_variance_threshold: float = 0.01,
    ) -> dict[str, torch.Tensor]:
        if samples < 2:
            raise ValueError("latent diagnostics require at least two samples")
        filtered = self._filter(batch)
        representation = self.motion.encode_history(filtered)
        prior = self.motion.prior(representation)
        recognition = self.motion.recognition(representation, batch.targets, batch.target_mask)
        variance_of_mean = recognition.loc.var(dim=0, unbiased=False)
        active_units = (variance_of_mean > active_variance_threshold).sum()
        kl_per_dimension = (
            torch.log(prior.scale / recognition.scale)
            + (
                recognition.scale.square()
                + (recognition.loc - prior.loc).square()
            )
            / (2 * prior.scale.square())
            - 0.5
        ).mean(dim=0)
        latent = prior.rsample((samples,)).permute(1, 0, 2)
        state = filtered.means[:, -1:, :].expand(-1, samples, -1)
        trajectories = self.motion.decode(
            state, latent, representation, self._query_offsets(batch)
        )
        endpoints = trajectories[:, :, -1]
        pairwise = torch.cdist(endpoints, endpoints)
        endpoint_diversity = pairwise.sum() / (
            endpoints.shape[0] * samples * (samples - 1)
        )
        latent_change = torch.linalg.vector_norm(latent[:, 0] - latent[:, 1], dim=-1)
        endpoint_change = torch.linalg.vector_norm(endpoints[:, 0] - endpoints[:, 1], dim=-1)
        decoder_sensitivity = (endpoint_change / latent_change.clamp_min(1e-8)).mean()
        return {
            "active_units": active_units,
            "kl_per_dimension": kl_per_dimension,
            "decoder_sensitivity": decoder_sensitivity,
            "endpoint_diversity": endpoint_diversity,
        }
