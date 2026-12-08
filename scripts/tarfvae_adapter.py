import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ais_rvae.contracts import Prediction

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/vendor"))
from tarfvae_vendor.TarfVAE import Model


class TARFVAEAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.coordinate_scale = 100.0
        config = SimpleNamespace(
            seq_len=60, pred_len=30, c_out=2, c_in=3, use_norm=True,
            latent_dim=128, d_model=512, flow_d_model=128,
            num_blocks=2, layers_per_block=1, num_mlpenc_blocks=4,
            num_mlpdec_blocks=4, kl_weight_ub=0.2, embed="timeF", freq="s",
            dropout=0.1, factor=1, output_attention=False, n_heads=8,
            pred_samples=128, quantile_pred_samples=128,
        )
        self.model = Model(config)

    def inputs(self, batch):
        valid = batch.observation_mask[..., :2].all(-1)
        indices = torch.arange(batch.history_length, device=valid.device)[None]
        previous = torch.where(valid, indices, 0).cummax(1).values
        history = batch.observations[..., :2].gather(1, previous[..., None].expand(-1, -1, 2)) / self.coordinate_scale
        if batch.context_times is None:
            ages = torch.arange(1 - batch.history_length, 1, device=history.device).expand(batch.batch_size, -1)
        else:
            ages = batch.context_times - batch.context_times[:, -1:]
        marks = ages.to(history.dtype).unsqueeze(-1) / 60
        return history, marks

    def loss(self, batch, quality_labels=None, paired_batch=None):
        history, marks = self.inputs(batch)
        target = torch.where(batch.target_mask[..., None], batch.targets / self.coordinate_scale, 0)
        offsets = batch.query_offsets
        if offsets is None:
            offsets = torch.arange(1, batch.horizon + 1, device=history.device)
        if offsets.ndim == 1:
            offsets = offsets.expand(batch.batch_size, -1)
        future_marks = offsets.to(history.dtype).unsqueeze(-1) / 60
        prediction, _, kl, weight = self.model(history, marks, target, future_marks)
        reconstruction = 0.5 * (prediction - target).square()[batch.target_mask].mean()
        return {"total": reconstruction + weight * kl, "predictive": reconstruction, "flow_kl": kl}

    def forward(self, batch, samples=128):
        history, marks = self.inputs(batch)
        self.model.quantile_pred_samples = samples
        _, paths = self.model.predict_quantile(history, marks, None, None, history.device)
        paths = paths.permute(1, 0, 2, 3) * self.coordinate_scale
        return Prediction(paths, paths)
