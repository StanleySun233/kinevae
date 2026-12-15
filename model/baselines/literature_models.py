import torch
from torch import nn

from model.contracts import Prediction
from model.vendor.socialvae.social_vae import SocialVAE
from util.experiment_data import social_cache
from model.baselines.social_neighbors import SynchronizedNeighborIndex


class SocialVAEAdapter(nn.Module):
    def __init__(self, horizon=30, neighbor_index=None, max_neighbors=8):
        super().__init__()
        self.model = SocialVAE(horizon, hidden_dim=128)
        self.horizon = horizon
        self.coordinate_scale = 10.0
        self.neighbor_index = neighbor_index
        self.max_neighbors = max_neighbors

    def _neighbor_index(self):
        if self.neighbor_index is None:
            self.neighbor_index = SynchronizedNeighborIndex(social_cache())
        return self.neighbor_index

    def inputs(self, batch, include_future=False):
        observed = batch.observation_mask[..., :2].all(-1)
        indices = torch.arange(batch.history_length, device=observed.device)[None]
        last_valid = torch.where(observed, indices, 0).cummax(dim=1).values
        positions = batch.observations[..., :2].gather(1, last_valid[..., None].expand(-1, -1, 2))
        positions = positions / self.coordinate_scale
        velocity = torch.diff(positions, dim=1, prepend=positions[:, :1])
        acceleration = torch.diff(velocity, dim=1, prepend=velocity[:, :1])
        history = torch.cat((positions, velocity, acceleration), -1).transpose(0, 1)
        if batch.context_times is None or batch.example_ids is None or batch.track_indices is None:
            neighbors = history.new_empty(batch.history_length + self.horizon, batch.batch_size, 0, 6)
            return history, neighbors
        index = self._neighbor_index()
        times = batch.context_times
        if include_future:
            offsets = batch.query_offsets
            if offsets.ndim == 1:
                offsets = offsets[None].expand(batch.batch_size, -1)
            future_times = batch.context_times[:, -1:] + offsets.to(batch.context_times)
            times = torch.cat((times, future_times), dim=1)
        neighbors = index.query(
            times,
            index.origins(batch.example_ids, batch.history_length),
            batch.track_indices,
            self.max_neighbors,
            self.coordinate_scale,
            batch.file_indices,
        ).to(history)
        if include_future:
            neighbors[batch.history_length:] = torch.where(
                batch.target_mask.T[..., None, None], neighbors[batch.history_length:], 1e9)
        return history, neighbors

    def loss(self, batch, quality_labels=None, paired_batch=None):
        history, neighbors = self.inputs(batch, include_future=True)
        targets = batch.targets.transpose(0, 1) / self.coordinate_scale
        errors, kl = self.model.learn(history, targets, neighbors)
        valid = batch.target_mask.T
        reconstruction = errors[valid].mean()
        divergence = kl[valid].mean()
        return {"total": reconstruction + divergence, "predictive": reconstruction, "latent_kl": divergence}

    def forward(self, batch, samples=128):
        history, neighbors = self.inputs(batch)
        paths = self.model(history, neighbors, n_predictions=samples)
        paths = paths.permute(2, 0, 1, 3) * self.coordinate_scale
        return Prediction(paths, paths)


def build_literature_model(name):
    if name in ('gru_cvae', 'student_t'):
        from model.baselines.matched import ModelConfig, build_model
        model = build_model(name, ModelConfig())
        model.coordinate_scale = 1.0
        return model
    if name == "socialvae":
        return SocialVAEAdapter()
    if name == "cofe":
        from model.baselines.cofe_adapter import COFEAdapter
        return COFEAdapter()
    if name == "t3vae":
        from model.baselines.t3vae_adapter import T3VAEAdapter
        return T3VAEAdapter()
    if name == "seneva":
        from model.baselines.seneva_adapter import SeNeVAAdapter
        return SeNeVAAdapter()
    if name == "tarfvae":
        from model.baselines.tarfvae_adapter import TARFVAEAdapter
        return TARFVAEAdapter()
    if name == "k2vae":
        from model.baselines.k2vae_adapter import K2VAEAdapter
        return K2VAEAdapter()
    raise ValueError(name)
