from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import StudentT

from ais_rvae.contracts import ModelBatch, Prediction
from ais_rvae.models.ais_rvae import AISRVAE
from ais_rvae.models.adaptive_residual_vae import AdaptiveResidualVAE
from ais_rvae.models.motion_cvae import MotionCVAE
from ais_rvae.models.routed_vae import RoutedVAE


@dataclass(frozen=True)
class ModelConfig:
    history_dim: int = 128
    latent_dim: int = 16
    horizon: int = 30
    filter_hidden_size: int = 64
    acceleration_scale: float = 0.1


class RawMotionPredictor(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        variational: bool,
        likelihood_family: str = "gaussian",
        generic_gate: bool = False,
    ) -> None:
        super().__init__()
        self.variational = variational
        self.likelihood_family = likelihood_family
        self.generic_gate = generic_gate
        self.encoder = nn.GRU(8, config.history_dim, batch_first=True)
        self.gate = nn.Linear(8, 4) if generic_gate else None
        self.motion = MotionCVAE(config.history_dim, config.latent_dim, config.horizon)
        self.horizon = config.horizon
        self.latent_dim = config.latent_dim

    def _representation(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor]:
        masked = torch.where(batch.observation_mask, batch.observations, torch.zeros_like(batch.observations))
        features = torch.cat((masked, batch.observation_mask.to(masked.dtype)), dim=-1)
        if self.gate is not None:
            masked = masked * torch.sigmoid(self.gate(features))
            features = torch.cat((masked, batch.observation_mask.to(masked.dtype)), dim=-1)
        _, hidden = self.encoder(features)
        return hidden[-1], masked[:, -1]

    def _query_offsets(self, batch: ModelBatch) -> torch.Tensor:
        if batch.query_offsets is not None:
            return batch.query_offsets.to(batch.observations)
        return torch.arange(
            1, self.horizon + 1, device=batch.observations.device, dtype=batch.observations.dtype
        ) * 10

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        representation, state = self._representation(batch)
        if self.variational:
            prior = self.motion.prior(representation)
            latent = prior.rsample((samples,)).permute(1, 0, 2)
            motion_loc, motion_scale = prior.loc, prior.scale
        else:
            latent = state.new_zeros(batch.batch_size, samples, self.latent_dim)
            motion_loc = state.new_zeros(batch.batch_size, self.latent_dim)
            motion_scale = state.new_zeros(batch.batch_size, self.latent_dim)
        states = state[:, None].expand(-1, samples, -1)
        means = self.motion.decode(states, latent, representation, self._query_offsets(batch))
        scale = self.motion.likelihood_scale()
        if self.likelihood_family == "student_t":
            draws = StudentT(3.0, means, scale[None, None]).rsample()
        else:
            draws = means + torch.randn_like(means) * scale[None, None]
        return Prediction(
            means,
            draws,
            likelihood_scale=scale,
            motion_loc=motion_loc,
            motion_scale=motion_scale,
            likelihood_family=self.likelihood_family,
        )

    def loss(
        self,
        batch: ModelBatch,
        quality_labels: torch.Tensor | None = None,
        paired_batch: ModelBatch | None = None,
    ) -> dict[str, torch.Tensor]:
        representation, state = self._representation(batch)
        if self.variational:
            prior = self.motion.prior(representation)
            recognition = self.motion.recognition(representation, batch.targets, batch.target_mask)
            latent = recognition.rsample()
            latent_kl = self.motion.kl(recognition, prior)
        else:
            latent = state.new_zeros(batch.batch_size, self.latent_dim)
            latent_kl = state.sum() * 0
        mean = self.motion.decode(
            state[:, None], latent[:, None], representation, self._query_offsets(batch)
        )[:, 0]
        scale = self.motion.likelihood_scale()
        if self.likelihood_family == "student_t":
            per_coordinate = -StudentT(3.0, mean, scale).log_prob(batch.targets)
        else:
            per_coordinate = 0.5 * ((batch.targets - mean) / scale).square()
            per_coordinate = per_coordinate + torch.log(scale) + 0.5 * math.log(2 * math.pi)
        per_step = per_coordinate.sum(dim=-1)
        per_sample = per_step.sum(dim=1) / batch.target_mask.sum(dim=1).clamp_min(1)
        predictive = per_step[batch.target_mask].mean()
        return {
            "total": predictive + 0.1 * latent_kl,
            "predictive": predictive,
            "latent_kl": latent_kl,
            "per_sample": per_sample,
        }


def build_model(name: str, config: ModelConfig) -> nn.Module:
    if name == "gru":
        return RawMotionPredictor(config, variational=False)
    if name == "gru_cvae":
        return RawMotionPredictor(config, variational=True)
    if name == "student_t":
        return RawMotionPredictor(config, variational=True, likelihood_family="student_t")
    if name == "generic_gate":
        return RawMotionPredictor(config, variational=True, generic_gate=True)
    if name == "adaptive_residual_vae":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
        )
    if name == "adaptive_residual_centered":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            center_samples=True,
        )
    if name == "adaptive_residual_point":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            point_weight=1.0,
            deterministic_training_latent=True,
        )
    if name == "adaptive_residual_centered45":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=45.0,
            center_samples=True,
        )
    if name == "adaptive_residual_masked":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
        )
    if name == "adaptive_residual_masked_point":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            point_weight=1.0,
            deterministic_training_latent=True,
        )
    if name == "adaptive_residual_masked_balanced":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            point_weight=0.25,
        )
    if name == "adaptive_residual_masked_temp05":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            prediction_temperature=0.5,
        )
    if name == "adaptive_residual_masked_hetero":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
        )
    if name == "adaptive_residual_masked_hetero_robust":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=5.0,
        )
    if name == "adaptive_residual_masked_hetero_robust_scale3":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=5.0,
            likelihood_scale_multiplier=3.0,
        )
    if name == "adaptive_residual_masked_hetero_robust_scale3_slope7":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=7.0,
            likelihood_scale_multiplier=3.0,
        )
    if name == "adaptive_residual_masked_hetero_robust_scale3_slope10":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=3.0,
        )
    if name == "adaptive_residual_masked_hetero_robust_scale3_velocity15":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=3.0,
            velocity_innovation_slope=15.0,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=3.0,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=4.0,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_df20":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_df20_regime_calibrated":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
            innovation_calibration_low_factor=0.15,
            innovation_calibration_high_factor=1.2,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_df20_regime_calibrated_low05_high1":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
            innovation_calibration_low_factor=0.5,
            innovation_calibration_high_factor=1.0,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_df20_regime_calibrated_low015_high11":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
            innovation_calibration_low_factor=0.15,
            innovation_calibration_high_factor=1.1,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_regime_calibrated_low015_high11_latenttemp05_high1":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            latent_temperature_low_factor=0.5,
            latent_temperature_high_factor=1.0,
            latent_temperature_threshold=0.1,
            latent_temperature_temperature=0.3,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
            innovation_calibration_low_factor=0.15,
            innovation_calibration_high_factor=1.1,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_regime_calibrated_low015_high11_latenttemp01_high1":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            latent_temperature_low_factor=0.1,
            latent_temperature_high_factor=1.0,
            latent_temperature_threshold=0.1,
            latent_temperature_temperature=0.3,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
            innovation_calibration_low_factor=0.15,
            innovation_calibration_high_factor=1.1,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_regime_calibrated_low015_high11_latenttemp005_high1":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            latent_temperature_low_factor=0.05,
            latent_temperature_high_factor=1.0,
            latent_temperature_threshold=0.1,
            latent_temperature_temperature=0.3,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
            innovation_calibration_low_factor=0.15,
            innovation_calibration_high_factor=1.1,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
    if name == "adaptive_residual_masked_hetero_robust_student_t_scale15_regime_adaptive_tail_low4_high20":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5,
            velocity_innovation_slope=15.0,
            likelihood_family="student_t",
            student_t_df=20.0,
            student_t_df_low=4.0,
            student_t_df_high=20.0,
            student_t_df_threshold=0.1,
            student_t_df_temperature=0.3,
            innovation_calibration_low_factor=0.15,
            innovation_calibration_high_factor=1.1,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
    if name == "adaptive_residual_masked_hetero_constant_floor":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=config.latent_dim,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
        )
    if name == "adaptive_residual_masked_floor_deterministic":
        return AdaptiveResidualVAE(
            history_dim=config.history_dim,
            latent_dim=0,
            horizon=config.horizon,
            innovation_scale=30.0,
            missing_scale=45.0,
            center_samples=True,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0,
            innovation_scale_slope=5.0,
        )
    common = {
        "history_dim": config.history_dim,
        "latent_dim": config.latent_dim,
        "horizon": config.horizon,
        "filter_hidden_size": config.filter_hidden_size,
        "acceleration_scale": config.acceleration_scale,
    }
    routed_variants = {
        "ais_rvae_v3": ("full", False),
        "ais_rvae_v3_binary": ("binary", False),
        "ais_rvae_v3_global": ("global", False),
        "ais_rvae_v3_filter": ("filter", False),
        "ais_rvae_v3_oracle": ("full", True),
        "ais_rvae_v3_robust": ("full", False),
    }
    if name in routed_variants:
        routing_mode, oracle_quality = routed_variants[name]
        propagation_mode = "joint" if name == "ais_rvae_v3_robust" else "mixture"
        return RoutedVAE(
            **common,
            routing_mode=routing_mode,
            oracle_quality=oracle_quality,
            propagation_mode=propagation_mode,
        )
    if name == "oracle_quality":
        return AISRVAE(**common, oracle_quality=True)
    if name == "ais_rvae_no_supervision":
        return AISRVAE(**common, quality_weight=0.0)
    if name == "ais_rvae_no_cf":
        return AISRVAE(**common, counterfactual_weight=0.0)
    if name == "ais_rvae":
        return AISRVAE(**common)
    if name == "ais_rvae_diagonal":
        return AISRVAE(**common, full_measurement_covariance=False)
    raise ValueError(f"unknown model: {name}")
