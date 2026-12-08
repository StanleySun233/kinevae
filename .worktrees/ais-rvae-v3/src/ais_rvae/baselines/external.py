from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as F

from ais_rvae.baselines.matched import ModelConfig, RawMotionPredictor
from ais_rvae.contracts import ModelBatch, Prediction


class NATRADenoiser(nn.Module):
    def __init__(self, history_dim: int) -> None:
        super().__init__()
        self.encoder = nn.GRU(8, history_dim, batch_first=True)
        self.output = nn.Linear(history_dim, 4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, observations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = torch.where(mask, observations, torch.zeros_like(observations))
        features = torch.cat((masked, mask.to(masked.dtype)), dim=-1)
        hidden, _ = self.encoder(features)
        return masked + self.output(hidden)


class NATRAAdapter(nn.Module):
    comparison_status = "protocol_adaptation"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.denoiser = NATRADenoiser(config.history_dim)
        self.backbone = RawMotionPredictor(config, variational=True)
        self.history_projection = nn.Linear(4, config.history_dim)
        self.future_projection = nn.Linear(2, config.history_dim)
        self.temperature = nn.Parameter(torch.tensor(0.1).log())
        self.margin = 0.1

    def _denoised_batch(self, batch: ModelBatch, observations: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> ModelBatch:
        denoised = self.denoiser(
            batch.observations if observations is None else observations,
            batch.observation_mask if mask is None else mask,
        )
        return replace(batch, observations=denoised)

    def _contrastive_loss(self, batch: ModelBatch, denoised: torch.Tensor) -> torch.Tensor:
        observed = denoised.mean(dim=1)
        future = torch.where(batch.target_mask[..., None], batch.targets, torch.zeros_like(batch.targets)).mean(dim=1)
        observed = F.normalize(self.history_projection(observed), dim=-1)
        future = F.normalize(self.future_projection(future), dim=-1)
        logits = observed @ future.T / self.temperature.exp().clamp_min(1e-3)
        labels = torch.arange(batch.batch_size, device=logits.device)
        return F.cross_entropy(logits, labels)

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        return self.backbone(self._denoised_batch(batch), samples=samples)

    def loss(self, batch: ModelBatch, quality_labels=None, paired_batch=None) -> dict[str, torch.Tensor]:
        denoised_batch = self._denoised_batch(batch)
        backbone_loss = self.backbone.loss(denoised_batch)
        random_mask = torch.rand_like(batch.observation_mask, dtype=torch.float32) > 0.15
        masked_mask = batch.observation_mask & random_mask
        masked_observations = torch.where(masked_mask, batch.observations, torch.zeros_like(batch.observations))
        reconstructed = self.denoiser(masked_observations, masked_mask)
        reconstruction_mask = batch.observation_mask & ~random_mask
        reconstruction = ((reconstructed - batch.observations).square()[reconstruction_mask]).mean() if reconstruction_mask.any() else backbone_loss["total"] * 0
        denoised_prediction = self.backbone(denoised_batch, samples=8)
        raw_prediction = self.backbone(batch, samples=8)
        denoised_error = torch.linalg.vector_norm(denoised_prediction.predictive_samples - batch.targets[:, None], dim=-1).mean(dim=-1).amin(dim=1)
        raw_error = torch.linalg.vector_norm(raw_prediction.predictive_samples - batch.targets[:, None], dim=-1).mean(dim=-1).amin(dim=1)
        ranking = F.relu(denoised_error - raw_error + self.margin).mean()
        mutual_information = self._contrastive_loss(batch, denoised_batch.observations)
        total = backbone_loss["total"] + 0.1 * ranking + 0.1 * reconstruction + 0.01 * mutual_information
        return {"total": total, "predictive": backbone_loss["predictive"], "ranking": ranking, "reconstruction": reconstruction, "mutual_information": mutual_information}


class K2VAEAdapter(nn.Module):
    comparison_status = "protocol_adaptation"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.horizon = config.horizon
        self.latent_dim = config.latent_dim
        self.history_dim = config.history_dim
        self.coordinate_scale = 1000.0
        self.encoder = nn.GRU(8, config.history_dim, batch_first=True)
        self.state_projection = nn.Linear(config.history_dim, config.latent_dim)
        self.target_encoder = nn.GRU(2, config.history_dim, batch_first=True)
        self.posterior_head = nn.Linear(config.history_dim, 2 * config.latent_dim)
        self.koopman = nn.Parameter(torch.eye(config.latent_dim) + 0.01 * torch.randn(config.latent_dim, config.latent_dim))
        self.kalman = nn.ModuleDict({"process": nn.Linear(config.latent_dim, config.latent_dim), "measurement": nn.Linear(config.latent_dim, config.latent_dim)})
        nn.init.eye_(self.kalman["process"].weight)
        nn.init.zeros_(self.kalman["process"].bias)
        nn.init.eye_(self.kalman["measurement"].weight)
        nn.init.zeros_(self.kalman["measurement"].bias)
        self.log_process_scale = nn.Parameter(torch.full((config.latent_dim,), -1.0))
        self.log_measurement_scale = nn.Parameter(torch.full((config.latent_dim,), -1.0))
        self.decoder = nn.Sequential(nn.Linear(config.latent_dim + 1, config.history_dim), nn.Tanh(), nn.Linear(config.history_dim, 2))
        self.history_decoder = nn.Linear(config.latent_dim, 4)
        self.raw_scale = nn.Parameter(torch.full((config.horizon, 2), math.log(math.expm1(10.0 - 1e-3))))

    def _transition_matrix(self) -> torch.Tensor:
        norm = torch.linalg.matrix_norm(self.koopman, ord=2)
        return self.koopman / norm.clamp_min(1.01) * 0.999

    def _relative_batch(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        origin = batch.observations[:, -1:, :2]
        observations = batch.observations.clone()
        observations[..., :2] = (observations[..., :2] - origin) / self.coordinate_scale
        targets = (batch.targets - origin) / self.coordinate_scale
        masked = torch.where(batch.observation_mask, observations, torch.zeros_like(observations))
        features = torch.cat((masked, batch.observation_mask.to(masked.dtype)), dim=-1)
        return features, observations, targets

    def _kalman_state(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features, observations, targets = self._relative_batch(batch)
        encoded, _ = self.encoder(features)
        measurements = self.state_projection(encoded)
        state = measurements[:, 0]
        variance = torch.ones_like(state)
        process_scale = F.softplus(self.log_process_scale) + 1e-3
        measurement_scale = F.softplus(self.log_measurement_scale) + 1e-3
        transition = self._transition_matrix()
        for step in range(1, batch.history_length):
            predicted = self.kalman["process"](state @ transition.T)
            predicted_variance = variance @ transition.square().T + process_scale.square()
            valid = batch.observation_mask[:, step].to(predicted.dtype).mean(dim=-1, keepdim=True).clamp_min(0.1)
            noise = measurement_scale.square() / valid
            gain = predicted_variance / (predicted_variance + noise)
            measurement = self.kalman["measurement"](measurements[:, step])
            state = predicted + gain * (measurement - predicted)
            variance = (1 - gain) * predicted_variance
        return state, variance.clamp_min(1e-5), targets

    def _posterior(self, targets: torch.Tensor, target_mask: torch.Tensor) -> Normal:
        masked = torch.where(target_mask[..., None], targets, torch.zeros_like(targets))
        _, hidden = self.target_encoder(masked)
        location, raw_scale = self.posterior_head(hidden[-1]).chunk(2, dim=-1)
        return Normal(location, F.softplus(raw_scale) + 1e-3)

    def _offsets(self, batch: ModelBatch) -> torch.Tensor:
        if batch.query_offsets is not None:
            offsets = batch.query_offsets.to(batch.observations)
            return offsets[None].expand(batch.batch_size, -1) if offsets.ndim == 1 else offsets
        return torch.arange(1, self.horizon + 1, device=batch.observations.device, dtype=batch.observations.dtype)[None].expand(batch.batch_size, -1) * 10

    def _decode(self, latent: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        batch, samples, _ = latent.shape
        state = latent
        scale = offsets[:, -1:].clamp_min(1)
        trajectories = []
        for step in range(self.horizon):
            normalized = (offsets[:, step] / scale[:, 0])[:, None, None].expand(-1, samples, -1)
            state = state @ self._transition_matrix().T
            trajectories.append(self.decoder(torch.cat((state, normalized), dim=-1)))
        return torch.stack(trajectories, dim=2)

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        state, variance, _ = self._kalman_state(batch)
        prior = Normal(state, variance.sqrt())
        latent = prior.rsample((samples,)).permute(1, 0, 2)
        relative_means = self._decode(latent, self._offsets(batch))
        origin = batch.observations[:, -1:, :2]
        means = relative_means * self.coordinate_scale + origin[:, None]
        scale = F.softplus(self.raw_scale) + 1e-3
        draws = means + torch.randn_like(means) * scale[None, None]
        return Prediction(means, draws, likelihood_scale=scale, motion_loc=prior.loc, motion_scale=prior.scale, likelihood_family="gaussian")

    def loss(self, batch: ModelBatch, quality_labels=None, paired_batch=None) -> dict[str, torch.Tensor]:
        state, variance, targets = self._kalman_state(batch)
        prior = Normal(state, variance.sqrt())
        posterior = self._posterior(targets, batch.target_mask)
        latent = posterior.rsample()[:, None]
        relative_mean = self._decode(latent, self._offsets(batch))[:, 0]
        scale = (F.softplus(self.raw_scale) + 1e-3) / self.coordinate_scale
        per_coordinate = 0.5 * ((targets - relative_mean) / scale).square() + torch.log(scale) + 0.5 * math.log(2 * math.pi)
        predictive = per_coordinate.sum(dim=-1)[batch.target_mask].mean()
        kl = kl_divergence(posterior, prior).sum(dim=-1).mean()
        features, relative_observations, _ = self._relative_batch(batch)
        encoded, _ = self.encoder(features)
        reconstruction = (self.history_decoder(self.state_projection(encoded)) - relative_observations).square()[batch.observation_mask].mean()
        total = predictive + 0.01 * kl + 0.1 * reconstruction
        return {"total": total, "predictive": predictive, "latent_kl": kl, "reconstruction": reconstruction}


class _K2MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class _K2Kalman(nn.Module):
    def __init__(self, state_dim: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.B = nn.Parameter(torch.eye(state_dim))
        self.F = nn.Parameter(torch.eye(state_dim))
        self.H = nn.Parameter(torch.eye(state_dim))
        self.log_q = nn.Parameter(torch.full((state_dim,), -1.0))
        self.log_r = nn.Parameter(torch.full((state_dim,), -1.0))

    def forward(
        self,
        initial: torch.Tensor,
        controls: torch.Tensor,
        measurements: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = initial.shape[0]
        state = initial
        covariance = torch.eye(self.state_dim, device=initial.device, dtype=initial.dtype)[None].expand(batch, -1, -1)
        q = F.softplus(self.log_q).square() + 1e-4
        r = F.softplus(self.log_r).square() + 1e-4
        eye = torch.eye(self.state_dim, device=initial.device, dtype=initial.dtype)[None]
        states = []
        covariances = []
        for step in range(controls.shape[1]):
            state_pred = state @ self.F.T + controls[:, step] @ self.B.T
            covariance_pred = self.F @ covariance @ self.F.T + torch.diag_embed(q.expand(batch, -1))
            innovation = measurements[:, step] - state_pred @ self.H.T
            system = self.H @ covariance_pred @ self.H.T + torch.diag_embed(r.expand(batch, -1))
            gain = torch.linalg.solve(
                system.transpose(-1, -2),
                (covariance_pred @ self.H.T).transpose(-1, -2),
            ).transpose(-1, -2)
            state = state_pred + (innovation[:, None] @ gain.transpose(-1, -2)).squeeze(1)
            residual = eye - gain @ self.H
            covariance = residual @ covariance_pred @ residual.transpose(-1, -2) + gain @ torch.diag_embed(r.expand(batch, -1)) @ gain.transpose(-1, -2)
            covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
            states.append(state)
            covariances.append(covariance)
        return torch.stack(states, dim=1), torch.stack(covariances, dim=1)


class K2VAEOfficialAdapter(nn.Module):
    comparison_status = "official_structure_adaptation"

    def __init__(self, config: ModelConfig, patch_len: int = 5) -> None:
        super().__init__()
        self.horizon = config.horizon
        self.patch_len = patch_len
        self.dynamic_dim = config.latent_dim
        self.history_channels = 4
        self.target_channels = 2
        self.encoder = _K2MLP(patch_len * self.history_channels, self.dynamic_dim, config.history_dim)
        self.decoder_mu = _K2MLP(self.dynamic_dim, patch_len * self.target_channels, config.history_dim)
        self.decoder_sigma = _K2MLP(self.dynamic_dim, patch_len * self.target_channels, config.history_dim)
        self.history_decoder = _K2MLP(self.dynamic_dim, patch_len * self.history_channels, config.history_dim)
        self.posterior_encoder = nn.GRU(self.target_channels, config.history_dim, batch_first=True)
        self.posterior_head = nn.Linear(config.history_dim, 2 * self.dynamic_dim)
        self.auxiliary = nn.GRU(self.dynamic_dim, self.dynamic_dim, batch_first=True)
        koopman = torch.randn(self.dynamic_dim, self.dynamic_dim)
        left, _, right = torch.linalg.svd(koopman, full_matrices=False)
        self.koopman = nn.Parameter(left @ right)
        self.kalman = _K2Kalman(self.dynamic_dim)

    def _transition(self) -> torch.Tensor:
        norm = torch.linalg.matrix_norm(self.koopman, ord=2)
        return self.koopman / norm.clamp_min(1.01)

    def _normalization(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = batch.observation_mask
        weight = mask.to(batch.observations.dtype)
        count = weight.sum(dim=1).clamp_min(1.0)
        mean = (batch.observations * weight).sum(dim=1) / count
        variance = ((batch.observations - mean[:, None]).square() * weight).sum(dim=1) / count
        scale = variance.sqrt().clamp_min(1e-3)
        history = torch.where(mask, (batch.observations - mean[:, None]) / scale[:, None], torch.zeros_like(batch.observations))
        targets = (batch.targets - mean[:, None, :2]) / scale[:, None, :2]
        return history, targets, mean, scale

    def _patchify(self, history: torch.Tensor) -> torch.Tensor:
        length = history.shape[1]
        padding = (-length) % self.patch_len
        if padding:
            history = torch.cat((history[:, -1:].expand(-1, padding, -1), history), dim=1)
        return history.reshape(history.shape[0], -1, self.patch_len * self.history_channels)

    def _history_latents(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        history, targets, mean, scale = self._normalization(batch)
        patches = self._patchify(history)
        encoded = self.encoder(patches)
        transition = self._transition()
        reconstructed = torch.cat((encoded[:, :1], encoded[:, :-1] @ transition.T), dim=1)
        residual = encoded - reconstructed
        correction, _ = self.auxiliary(residual)
        filtered, covariance = self.kalman(encoded[:, -1], correction[:, 1:], encoded[:, 1:])
        prior_loc = filtered[:, -1]
        prior_scale = covariance[:, -1].diagonal(dim1=-2, dim2=-1).clamp_min(1e-5).sqrt()
        return prior_loc, prior_scale, targets, encoded

    def _posterior(self, targets: torch.Tensor, target_mask: torch.Tensor) -> Normal:
        encoded, _ = self.posterior_encoder(torch.where(target_mask[..., None], targets, torch.zeros_like(targets)))
        location, raw_scale = self.posterior_head(encoded[:, -1]).chunk(2, dim=-1)
        return Normal(location, F.softplus(raw_scale) + 1e-3)

    def _decode_normalized(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, samples, _ = latent.shape
        transition = self._transition()
        states = latent
        steps = math.ceil(self.horizon / self.patch_len)
        means = []
        scales = []
        for _ in range(steps):
            states = states @ transition.T
            means.append(self.decoder_mu(states.reshape(batch * samples, -1)).reshape(batch, samples, self.patch_len, self.target_channels))
            scales.append(F.softplus(self.decoder_sigma(states.reshape(batch * samples, -1)).reshape(batch, samples, self.patch_len, self.target_channels)) + 1e-3)
        return torch.cat(means, dim=2)[:, :, : self.horizon], torch.cat(scales, dim=2)[:, :, : self.horizon]

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        prior_loc, prior_scale, _, _ = self._history_latents(batch)
        prior = Normal(prior_loc, prior_scale)
        latent = prior.rsample((samples,)).permute(1, 0, 2)
        normalized_mean, normalized_scale = self._decode_normalized(latent)
        _, _, mean, scale = self._normalization(batch)
        means = normalized_mean * scale[:, None, None, :2] + mean[:, None, None, :2]
        likelihood_scale = normalized_scale * scale[:, None, None, :2]
        draws = means + torch.randn_like(means) * likelihood_scale
        return Prediction(means, draws, likelihood_scale=likelihood_scale, motion_loc=prior.loc, motion_scale=prior.scale)

    def loss(self, batch: ModelBatch, quality_labels=None, paired_batch=None) -> dict[str, torch.Tensor]:
        prior_loc, prior_scale, targets, encoded = self._history_latents(batch)
        prior = Normal(prior_loc, prior_scale)
        posterior = self._posterior(targets, batch.target_mask)
        latent = posterior.loc[:, None]
        normalized_mean, normalized_scale = self._decode_normalized(latent)
        per_coordinate = 0.5 * ((targets[:, None] - normalized_mean) / normalized_scale).square()
        per_coordinate = per_coordinate + torch.log(normalized_scale) + 0.5 * math.log(2 * math.pi)
        per_step = per_coordinate.sum(dim=-1)
        predictive = per_step[:, 0][batch.target_mask].mean()
        latent_kl = kl_divergence(posterior, prior).sum(dim=-1).mean()
        reconstructed = self.history_decoder(encoded).reshape(encoded.shape[0], encoded.shape[1], self.patch_len, self.history_channels)
        history, _, _, _ = self._normalization(batch)
        reconstruction = (reconstructed.reshape_as(self._patchify(history)) - self._patchify(history)).square().mean()
        total = predictive + 0.01 * latent_kl + 0.1 * reconstruction
        return {"total": total, "predictive": predictive, "latent_kl": latent_kl, "reconstruction": reconstruction}


class _K2OfficialAuxiliary(nn.Module):
    def __init__(self, dynamic_dim: int, history_patches: int, future_steps: int, model_dim: int = 128) -> None:
        super().__init__()
        self.adaptation = nn.Linear(dynamic_dim, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(history_patches * model_dim, future_steps * dynamic_dim)
        self.future_steps = future_steps
        self.dynamic_dim = dynamic_dim

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(self.adaptation(value))
        output = self.head(encoded.reshape(encoded.shape[0], -1))
        return output.reshape(value.shape[0], self.future_steps, self.dynamic_dim)


class K2VAEOfficialAISAdapter(nn.Module):
    comparison_status = "official_structure_adaptation_v2"

    def __init__(self, config: ModelConfig, patch_len: int = 10) -> None:
        super().__init__()
        self.history_length = 60
        self.horizon = config.horizon
        self.patch_len = patch_len
        self.history_channels = 4
        self.target_channels = 2
        self.history_patches = math.ceil(self.history_length / patch_len)
        self.future_steps = math.ceil(self.horizon / patch_len)
        self.padding_len = self.patch_len * self.history_patches - self.history_length
        self.dynamic_dim = config.latent_dim
        self.encoder = _K2MLP(patch_len * self.history_channels, self.dynamic_dim, 256)
        self.decoder_mu = _K2MLP(self.dynamic_dim, patch_len * self.target_channels, 256)
        self.decoder_sigma = _K2MLP(self.dynamic_dim, patch_len * self.target_channels, 256)
        self.history_decoder = _K2MLP(self.dynamic_dim, patch_len * self.history_channels, 256)
        self.auxiliary = _K2OfficialAuxiliary(
            self.dynamic_dim,
            self.history_patches,
            self.future_steps,
            model_dim=min(128, max(32, config.history_dim)),
        )
        koopman = torch.randn(self.dynamic_dim, self.dynamic_dim)
        left, _, right = torch.linalg.svd(koopman, full_matrices=False)
        self.koopman = nn.Parameter(left @ right)
        self.kalman = _K2Kalman(self.dynamic_dim)
        self.register_buffer("scale_floor", torch.tensor([10.0, 10.0, 0.5, 0.5]))
        self.normalized_sigma_floor = 0.05
        self.weight_beta = 0.01
        self.nll_threshold = 100.0

    def _transition(self) -> torch.Tensor:
        norm = torch.linalg.matrix_norm(self.koopman, ord=2)
        return self.koopman / norm.clamp_min(1.01)

    def _normalization(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = batch.observation_mask
        weight = mask.to(batch.observations.dtype)
        count = weight.sum(dim=1).clamp_min(1.0)
        mean = (batch.observations * weight).sum(dim=1) / count
        variance = ((batch.observations - mean[:, None]).square() * weight).sum(dim=1) / count
        scale = torch.maximum(variance.sqrt(), self.scale_floor.to(batch.observations))
        history = torch.where(mask, (batch.observations - mean[:, None]) / scale[:, None], torch.zeros_like(batch.observations))
        targets = (batch.targets - mean[:, None, :2]) / scale[:, None, :2]
        return history, targets, mean, scale

    def _patchify(self, history: torch.Tensor) -> torch.Tensor:
        if history.shape[1] < self.history_length:
            history = torch.cat(
                (history[:, :1].expand(-1, self.history_length - history.shape[1], -1), history),
                dim=1,
            )
        elif history.shape[1] > self.history_length:
            history = history[:, -self.history_length:]
        if self.padding_len:
            history = torch.cat((history[:, -self.padding_len:], history), dim=1)
        return history.reshape(history.shape[0], self.history_patches, self.patch_len * self.history_channels)

    def _koopman_forward(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        transition = self._transition()
        reconstructed = torch.cat((encoded[:, :1], encoded[:, :-1] @ transition.T), dim=1)
        transition_step = torch.linalg.matrix_power(transition, self.future_steps)
        if self.future_steps <= self.history_patches:
            future = encoded[:, -self.future_steps:] @ transition_step.T
        else:
            future = encoded[:, -1:]
            generated = []
            for _ in range(self.future_steps):
                future = future @ transition.T
                generated.append(future)
            future = torch.cat(generated, dim=1)
        return reconstructed, future

    def _encode(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        history, targets, mean, scale = self._normalization(batch)
        encoded = self.encoder(self._patchify(history))
        reconstructed, koopman_future = self._koopman_forward(encoded)
        residual = encoded - reconstructed
        controls = self.auxiliary(residual)
        filtered, covariance = self.kalman(encoded[:, -1], controls, koopman_future)
        future_latent = filtered + controls
        return reconstructed, future_latent, covariance, targets, mean, scale, batch.history_length

    def _decode_history(self, encoded: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor, history_length: int) -> torch.Tensor:
        output = self.history_decoder(encoded).reshape(encoded.shape[0], self.history_patches, self.patch_len, self.history_channels)
        output = output.reshape(encoded.shape[0], -1, self.history_channels)[:, -history_length:]
        return output * scale[:, None] + mean[:, None]

    def _decode_future(self, latent: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, samples, steps, _ = latent.shape
        flat = latent.reshape(batch * samples * steps, self.dynamic_dim)
        normalized_mean = self.decoder_mu(flat).reshape(batch, samples, steps * self.patch_len, self.target_channels)[:, :, : self.horizon]
        normalized_scale = F.softplus(self.decoder_sigma(flat)).reshape(batch, samples, steps * self.patch_len, self.target_channels)[:, :, : self.horizon]
        normalized_scale = normalized_scale.clamp_min(self.normalized_sigma_floor)
        location = normalized_mean * scale[:, None, None, :2] + mean[:, None, None, :2]
        likelihood_scale = normalized_scale * scale[:, None, None, :2]
        return location, likelihood_scale

    def _prior_noise(self, covariance: torch.Tensor, samples: int) -> torch.Tensor:
        diagonal = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(1e-5).sqrt()
        return torch.randn(
            covariance.shape[0], samples, covariance.shape[1], covariance.shape[2],
            device=covariance.device,
            dtype=covariance.dtype,
        ) * diagonal[:, None]

    def forward(self, batch: ModelBatch, samples: int = 128) -> Prediction:
        _, future_latent, covariance, _, mean, scale, _ = self._encode(batch)
        latent = future_latent[:, None] + self._prior_noise(covariance, samples)
        means, likelihood_scale = self._decode_future(latent, mean, scale)
        draws = means + torch.randn_like(means) * likelihood_scale
        return Prediction(
            means,
            draws,
            likelihood_scale=likelihood_scale,
            motion_loc=future_latent[:, -1],
            motion_scale=covariance[:, -1].diagonal(dim1=-2, dim2=-1).clamp_min(1e-5).sqrt(),
        )

    def loss(self, batch: ModelBatch, quality_labels=None, paired_batch=None) -> dict[str, torch.Tensor]:
        reconstructed_latent, future_latent, covariance, normalized_targets, mean, scale, history_length = self._encode(batch)
        history, _, _, _ = self._normalization(batch)
        reconstructed = self._decode_history(reconstructed_latent, mean, scale, history_length)
        history_error = ((reconstructed - batch.observations) / scale[:, None]).square()
        history_reconstruction = history_error[batch.observation_mask].mean()
        latent = future_latent[:, None]
        future_mean, future_scale = self._decode_future(latent, mean, scale)
        target_mask = batch.target_mask[..., None]
        normalized_mean = (future_mean[:, 0] - mean[:, None, :2]) / scale[:, None, :2]
        future_mse = ((normalized_mean - normalized_targets).square()[target_mask.expand_as(normalized_mean)]).mean()
        per_coordinate = 0.5 * ((batch.targets - future_mean[:, 0]) / future_scale[:, 0]).square()
        per_coordinate = per_coordinate + torch.log(future_scale[:, 0]) + 0.5 * math.log(2 * math.pi)
        nll = per_coordinate.sum(dim=-1)[batch.target_mask].mean()
        covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
        diagonal = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(1e-5)
        kl = 0.5 * (diagonal.sum(dim=-1) - torch.linalg.slogdet(covariance + 1e-5 * torch.eye(self.dynamic_dim, device=covariance.device)[None, None]).logabsdet - self.dynamic_dim).mean()
        nll_weight = (nll.detach() < self.nll_threshold).to(nll.dtype)
        total = history_reconstruction + future_mse + nll_weight * nll + self.weight_beta * kl
        return {
            "total": total,
            "predictive": nll,
            "history_reconstruction": history_reconstruction,
            "future_mean": future_mse,
            "latent_kl": kl,
        }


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


def build_external(name: str, config: ModelConfig) -> nn.Module:
    if name == "natra":
        return NATRAAdapter(config)
    if name == "k2vae":
        return K2VAEAdapter(config)
    if name == "k2vae_official":
        return K2VAEOfficialAdapter(config)
    if name == "k2vae_official_v2":
        return K2VAEOfficialAISAdapter(config)
    if name == "mv_kalman_gru":
        return MultipleVariationalKalmanGRU(config)
    raise ValueError(f"unknown external baseline: {name}")
