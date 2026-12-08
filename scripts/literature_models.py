import importlib.util
from pathlib import Path

import torch
from torch import nn

from ais_rvae.contracts import Prediction
from social_neighbors import SynchronizedNeighborIndex


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SocialVAEAdapter(nn.Module):
    def __init__(self, horizon=30, neighbor_index=None, max_neighbors=8):
        super().__init__()
        core = load_module("socialvae_core", ROOT / "research/vendor/socialvae/social_vae.py")
        self.model = core.SocialVAE(horizon, hidden_dim=128)
        self.horizon = horizon
        self.coordinate_scale = 10.0
        self.neighbor_index = neighbor_index
        self.max_neighbors = max_neighbors

    def _neighbor_index(self):
        if self.neighbor_index is None:
            native = torch.load(ROOT / "data/processed/ais_native_v1.pt", map_location="cpu", mmap=True, weights_only=False)
            self.neighbor_index = SynchronizedNeighborIndex(native)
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
        from ais_rvae.baselines.matched import ModelConfig, build_model
        model = build_model(name, ModelConfig())
        model.coordinate_scale = 1.0
        return model
    if name == "socialvae":
        return SocialVAEAdapter()
    if name == "cofe":
        from cofe_adapter import COFEAdapter
        return COFEAdapter()
    if name == "t3vae":
        from t3vae_adapter import T3VAEAdapter
        return T3VAEAdapter()
    if name == "seneva":
        from seneva_adapter import SeNeVAAdapter
        return SeNeVAAdapter()
    if name == "tarfvae":
        from tarfvae_adapter import TARFVAEAdapter
        return TARFVAEAdapter()
    if name == "k2vae":
        from k2vae_adapter import K2VAEAdapter
        return K2VAEAdapter()
    raise ValueError(name)
