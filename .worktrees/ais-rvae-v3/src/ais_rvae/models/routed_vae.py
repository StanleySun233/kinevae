from __future__ import annotations

import math

import torch
from torch.distributions import Categorical, Normal

from ais_rvae.contracts import FilterOutput, ModelBatch, Prediction
from ais_rvae.models.ais_rvae import AISRVAE
from ais_rvae.models.component_router import ComponentRoutingFilter


class RoutedVAE(AISRVAE):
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
        routing_mode: str = "full",
        propagation_mode: str = "mixture",
    ) -> None:
        super().__init__(
            history_dim, latent_dim, horizon, filter_hidden_size,
            acceleration_scale, beta, observation_weight, quality_weight,
            counterfactual_weight, oracle_quality,
        )
        if oracle_quality and routing_mode != "full":
            raise ValueError("oracle quality requires full routing")
        self.quality_filter = ComponentRoutingFilter(
            filter_hidden_size,
            acceleration_scale,
            routing_mode=routing_mode,
            propagation_mode=propagation_mode,
        )

    def _oracle_labels(
        self, batch: ModelBatch, quality_labels: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        labels = batch.quality_labels if quality_labels is None else quality_labels
        if not self.oracle_quality or labels is None:
            return None
        return torch.where((labels > 0).any(dim=1, keepdim=True), labels, -1)

    def _filter(
        self, batch: ModelBatch, quality_labels: torch.Tensor | None = None,
    ) -> FilterOutput:
        if batch.context_times is None:
            raise ValueError("AIS-RVAE requires context times")
        return self.quality_filter(
            batch.observations, batch.context_times, batch.observation_mask,
            self._oracle_labels(batch, quality_labels),
        )

    def _decode_components(
        self,
        batch: ModelBatch,
        filtered: FilterOutput,
        representation: torch.Tensor,
        latent: torch.Tensor,
        quality_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, samples, latent_dim = latent.shape
        states = filtered.component_means[:, -1, :, None].expand(-1, -1, samples, -1)
        states = states.reshape(batch_size, 4 * samples, 4)
        shared_latent = latent[:, None].expand(-1, 4, -1, -1)
        shared_latent = shared_latent.reshape(batch_size, 4 * samples, latent_dim)
        means = self.motion.decode(states, shared_latent, representation, self._query_offsets(batch))
        log_weights = filtered.mode_logits[:, -1]
        labels = self._oracle_labels(batch, quality_labels)
        if labels is not None:
            selected = labels[:, -1:]
            routes = torch.arange(4, device=labels.device)[None]
            oracle_logits = torch.where(routes == selected, 0.0, -torch.inf)
            log_weights = torch.where(selected >= 0, oracle_logits, log_weights)
        logits = (log_weights[:, :, None] - math.log(samples)).expand(-1, -1, samples)
        return means, states, logits.reshape(batch_size, 4 * samples)

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        filtered = self._filter(batch)
        representation = self.motion.encode_history(filtered)
        prior = self.motion.prior(representation)
        latent = prior.rsample((samples,)).permute(1, 0, 2)
        means, states, logits = self._decode_components(batch, filtered, representation, latent)
        selected = Categorical(logits=logits).sample((samples,)).T
        selected_means = means.gather(1, selected[..., None, None].expand(-1, -1, self.horizon, 2))
        scale = self.motion.likelihood_scale()
        draws = selected_means + torch.randn_like(selected_means) * scale
        return Prediction(
            component_means=means,
            samples=draws,
            likelihood_scale=scale,
            component_logits=logits,
            filter_output=filtered,
            motion_loc=prior.loc,
            motion_scale=prior.scale,
            state_samples=states,
        )

    def _predictive_loss(
        self,
        means: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        means = torch.where(mask[:, None, :, None], means, 0)
        target = torch.where(mask[..., None], target, 0)
        log_density = Normal(means, self.motion.likelihood_scale()).log_prob(target[:, None])
        trajectory_density = torch.where(mask[:, None, :, None], log_density, 0).sum((2, 3))
        log_weights = torch.log_softmax(logits, dim=-1)
        mixture = torch.logsumexp(trajectory_density + log_weights, dim=1)
        return -mixture[mask.any(dim=1)].mean()

    def _quality_loss(self, filtered: FilterOutput, labels: torch.Tensor | None) -> torch.Tensor:
        mode = self.quality_filter.routing_mode
        if labels is None or mode == "filter":
            return filtered.means.new_zeros(())
        valid = labels >= 0
        if not valid.any():
            return filtered.means.new_zeros(())
        logits = filtered.mode_logits[valid]
        labels = labels[valid]
        if mode == "binary":
            position = torch.stack((torch.logsumexp(logits[:, [0, 2]], -1),
                                    torch.logsumexp(logits[:, [1, 3]], -1)), -1)
            velocity = torch.stack((torch.logsumexp(logits[:, [0, 1]], -1),
                                    torch.logsumexp(logits[:, [2, 3]], -1)), -1)
            position_target = ((labels == 1) | (labels == 3)).long()
            velocity_target = (labels >= 2).long()
            return -(position.gather(1, position_target[:, None])
                     + velocity.gather(1, velocity_target[:, None])).mean()
        if mode == "global":
            labels = (labels > 0).long() * 3
        return -logits.gather(1, labels[:, None]).mean()

    def loss(
        self,
        batch: ModelBatch,
        quality_labels: torch.Tensor | None = None,
        paired_batch: ModelBatch | None = None,
    ) -> dict[str, torch.Tensor | FilterOutput | Normal]:
        labels = batch.quality_labels if quality_labels is None else quality_labels
        filtered = self._filter(batch, labels)
        representation = self.motion.encode_history(filtered)
        prior = self.motion.prior(representation)
        recognition = self.motion.recognition(representation, batch.targets, batch.target_mask)
        latent = recognition.rsample()[:, None]
        means, _, logits = self._decode_components(batch, filtered, representation, latent, labels)
        predictive = self._predictive_loss(means, batch.targets, batch.target_mask, logits)
        latent_kl = self.motion.kl(recognition, prior)
        observation = self._observation_loss(filtered)
        quality = self._quality_loss(filtered, labels)
        paired_quality = predictive.new_zeros(())
        counterfactual = predictive.new_zeros(())
        if paired_batch is not None:
            nominal_labels = torch.zeros_like(paired_batch.observation_mask[..., 0], dtype=torch.long)
            paired_filtered = self._filter(paired_batch, nominal_labels)
            paired_representation = self.motion.encode_history(paired_filtered)
            paired_prior = self.motion.prior(paired_representation)
            paired_quality = self._quality_loss(paired_filtered, nominal_labels)
            counterfactual = self.motion.symmetric_kl(prior, paired_prior)
        total = (
            predictive + self.beta * latent_kl + self.observation_weight * observation
            + self.quality_weight * (quality + paired_quality)
            + self.counterfactual_weight * counterfactual
        )
        return {
            "total": total,
            "predictive": predictive,
            "latent_kl": latent_kl,
            "observation": observation,
            "quality": quality,
            "paired_quality": paired_quality,
            "counterfactual": counterfactual,
            "filter_output": filtered,
            "motion_prior": prior,
            "recognition": recognition,
        }
