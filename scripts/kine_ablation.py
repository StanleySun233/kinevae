from pathlib import Path
import sys

import torch
from torch.distributions import kl_divergence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.worktrees/ais-rvae-v3/src'))

from ais_rvae.models.adaptive_residual_vae import AdaptiveResidualVAE


VARIANTS = ('full', 'wo_anchor', 'wo_latent', 'wo_likelihood', 'wo_pair', 'base_kl', 'anchor_only', 'likelihood_only', 'wo_consensus', 'wo_diversity')


class KineAblation(AdaptiveResidualVAE):
    def __init__(self, variant='full'):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(
            history_dim=128, latent_dim=16, horizon=30,
            innovation_scale=30.0, missing_scale=45.0, center_samples=True,
            latent_temperature_low_factor=0.05,
            latent_temperature_high_factor=1.0,
            latent_temperature_threshold=0.1,
            latent_temperature_temperature=0.3,
            heteroscedastic_scale=True,
            innovation_scale_floor=5.0, innovation_scale_slope=10.0,
            likelihood_scale_multiplier=1.5, velocity_innovation_slope=15.0,
            likelihood_family='student_t', student_t_df=20.0,
            innovation_calibration_low_factor=0.15,
            innovation_calibration_high_factor=1.1,
            innovation_calibration_threshold=0.1,
            innovation_calibration_temperature=0.3,
        )
        self.variant = variant
        if variant in ('wo_latent', 'anchor_only', 'likelihood_only'):
            self.latent_temperature_low_factor = None
            self.latent_temperature_high_factor = None
        if variant in ('wo_likelihood', 'anchor_only'):
            self.innovation_scale_slope = 0.0
            self.velocity_innovation_slope = 0.0
            self.innovation_calibration_low_factor = 1.0
            self.innovation_calibration_high_factor = 1.0

    def adaptive_state(self, batch):
        if self.variant != 'wo_anchor':
            return super().adaptive_state(batch)
        indices = torch.arange(batch.history_length, device=batch.observations.device)
        valid = batch.observation_mask
        last = torch.where(valid, indices[None, :, None], -1).amax(dim=1)
        state = batch.observations.gather(1, last.clamp_min(0)[:, None]).squeeze(1)
        return torch.where(last >= 0, state, torch.zeros_like(state))

    def loss(self, batch, quality_labels=None, paired_batch=None):
        if self.variant in ('wo_pair', 'anchor_only', 'likelihood_only'):
            paired_batch = None
        result = super().loss(batch, quality_labels, paired_batch)
        if self.variant == 'base_kl':
            _, base = self._base(batch)
            representation = self._representation(batch)
            prior = self.prior(representation)
            posterior = self.recognition(representation, batch.targets - base, batch.target_mask)
            base_kl = kl_divergence(posterior, prior).sum(-1).mean()
            result['total'] = result['total'] + self.beta * (base_kl - result['latent_kl'])
            result['latent_kl'] = base_kl
        return result
