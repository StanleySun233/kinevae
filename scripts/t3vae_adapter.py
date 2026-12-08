import math

import torch
from torch import nn

from ais_rvae.contracts import Prediction


class T3VAEAdapter(nn.Module):
    def __init__(self, horizon=30, latent_dim=32, nu=5.0, reconstruction_sigma=0.1):
        super().__init__()
        self.coordinate_scale = 100.0
        self.horizon = horizon
        self.n_dim = 2 * horizon
        self.latent_dim = latent_dim
        self.nu = nu
        self.reconstruction_sigma = reconstruction_sigma
        self.gamma = -2 / (nu + self.n_dim + latent_dim)
        log_normalizer = math.lgamma((nu + self.n_dim) / 2) - math.lgamma(nu / 2) - self.n_dim / 2 * math.log(nu * math.pi)
        log_base = -self.n_dim * math.log(reconstruction_sigma) + log_normalizer - math.log(nu + self.n_dim - 2) + math.log(nu - 2)
        self.tau = math.exp(2 * log_base / (nu + self.n_dim - 2))
        self.regularizer_constant = (1 + latent_dim / (nu + self.n_dim - 2)) * math.exp(-self.gamma / (1 + self.gamma) * log_base)
        self.context_encoder = nn.GRU(9, 128, batch_first=True)
        self.posterior = nn.Sequential(nn.Linear(128 + self.n_dim + horizon, 256), nn.LeakyReLU(), nn.Linear(256, 2 * latent_dim))
        self.decoder = nn.Sequential(nn.Linear(128 + latent_dim, 256), nn.LeakyReLU(), nn.Linear(256, 256), nn.LeakyReLU(), nn.Linear(256, self.n_dim))

    def context(self, batch):
        observations = torch.where(batch.observation_mask, batch.observations, 0)
        values = observations / observations.new_tensor([100, 100, 10, 10])
        if batch.context_times is None:
            intervals = values.new_zeros(*values.shape[:2], 1)
        else:
            times = batch.context_times
            intervals = torch.diff(times, dim=1, prepend=times[:, :1]).to(values.dtype).unsqueeze(-1) / 60
        inputs = torch.cat((values, batch.observation_mask.to(values.dtype), intervals), -1)
        return self.context_encoder(inputs)[1][-1]

    def loss(self, batch, quality_labels=None, paired_batch=None):
        context = self.context(batch)
        target = torch.where(batch.target_mask[..., None], batch.targets / self.coordinate_scale, 0)
        encoded = self.posterior(torch.cat((context, target.flatten(1), batch.target_mask.to(target.dtype)), -1))
        mean, log_variance = encoded.chunk(2, -1)
        chi = torch.distributions.Chi2(mean.new_tensor(self.nu + self.n_dim)).rsample((batch.batch_size, 1))
        latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean) * torch.sqrt(self.nu / chi)
        prediction = self.decoder(torch.cat((context, latent), -1)).reshape_as(target)
        squared_error = (prediction - target).square().sum(-1)
        reconstruction = ((squared_error * batch.target_mask).sum(-1) * self.horizon / batch.target_mask.sum(-1)).mean() / self.reconstruction_sigma ** 2
        trace = self.nu / (self.nu + self.n_dim - 2) * log_variance.exp().sum(-1)
        determinant = torch.exp(-self.gamma / (2 + 2 * self.gamma) * log_variance.sum(-1))
        regularizer = (mean.square().sum(-1) + trace - self.nu * self.regularizer_constant * determinant + self.nu * self.tau).mean()
        return {"total": reconstruction + regularizer, "predictive": reconstruction, "power_regularizer": regularizer}

    def forward(self, batch, samples=128):
        context = self.context(batch)
        shape = (batch.batch_size, samples)
        prior_df = self.nu + self.n_dim
        chi = torch.distributions.Chi2(context.new_tensor(prior_df)).sample((*shape, 1))
        latent = torch.randn(*shape, self.latent_dim, device=context.device, dtype=context.dtype) * torch.sqrt(self.nu * self.tau / chi)
        repeated_context = context[:, None].expand(-1, samples, -1)
        means = self.decoder(torch.cat((repeated_context, latent), -1)).reshape(*shape, self.horizon, 2) * self.coordinate_scale
        decoder_chi = torch.distributions.Chi2(context.new_tensor(self.nu + self.latent_dim)).sample(shape)
        scale = self.reconstruction_sigma * self.coordinate_scale * torch.sqrt((self.nu + latent.square().sum(-1)) / decoder_chi)
        scales = scale[..., None, None].expand_as(means)
        paths = means + scales * torch.randn_like(means)
        return Prediction(means, paths, likelihood_scale=scales)
