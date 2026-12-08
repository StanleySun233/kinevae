import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ais_rvae.contracts import Prediction


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/vendor"))
from k2vae_vendor.k2vae import k2VAE


class K2VAEAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.coordinate_scale = 1000.0
        self.config = SimpleNamespace(
            seq_len=60, pred_len=30, patch_len=10, multistep=True,
            dynamic_dim=128, hidden_layers=3, hidden_dim=256, n_vars=2,
            d_model=128, d_ff=256, e_layers=1, dropout=0.1,
            activation="relu", n_heads=4, factor=3, sample_schedule=20,
            init_kalman="identity", init_koopman="dynamic",
        )
        self.model = k2VAE(self.config)

    def inputs(self, batch):
        valid = batch.observation_mask[..., :2].all(-1)
        indices = torch.arange(batch.history_length, device=valid.device)[None]
        previous = torch.where(valid, indices, 0).cummax(1).values
        return batch.observations[..., :2].gather(1, previous[..., None].expand(-1, -1, 2)) / self.coordinate_scale

    def loss(self, batch, quality_labels=None, paired_batch=None):
        inputs = self.inputs(batch)
        target = torch.where(batch.target_mask[..., None], batch.targets / self.coordinate_scale, 0)
        reconstruction, prior, posterior = self.model(inputs)
        mask = batch.target_mask
        rec_loss = (reconstruction - inputs).square().mean() + (posterior.loc - target).square()[mask].mean()
        nll = -posterior.log_prob(target)[mask].mean()
        covariance = prior.covariance_matrix
        kl = 0.5 * (covariance.diagonal(dim1=-2, dim2=-1).sum(-1) + prior.loc.square().sum(-1) - prior.loc.shape[-1] - torch.linalg.slogdet(covariance).logabsdet).mean()
        total = rec_loss + torch.where(nll < 100, nll, nll.new_zeros(())) + 0.01 * kl
        return {"total": total, "predictive": nll, "latent_kl": kl}

    def forward(self, batch, samples=128):
        reconstructed, latent, _ = self.model.encode(self.inputs(batch))
        schedule = min(self.config.sample_schedule, samples)
        distributions = []
        for _ in range(schedule):
            _, distribution = self.model.decode(reconstructed, latent + torch.randn_like(latent))
            distributions.append(distribution)
        means = torch.stack([dist.loc for dist in distributions], 1) * self.coordinate_scale
        scales = torch.stack([dist.scale for dist in distributions], 1) * self.coordinate_scale
        counts = means.new_full((schedule,), samples // schedule, dtype=torch.long)
        counts[-1] = samples - counts[:-1].sum()
        components = torch.repeat_interleave(torch.arange(schedule, device=means.device), counts)
        selected_means = means[:, components]
        selected_scales = scales[:, components]
        paths = selected_means if samples == schedule else selected_means + selected_scales * torch.randn_like(selected_means)
        logits = counts.to(means.dtype).log().expand(batch.batch_size, -1)
        return Prediction(means, paths, likelihood_scale=scales, component_logits=logits)
