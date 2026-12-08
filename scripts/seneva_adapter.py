import sys
from pathlib import Path

import torch
from torch import nn

from ais_rvae.contracts import Prediction

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/vendor"))
from seneva_vendor.attention import AttentionLayer
from seneva_vendor.decoder import GenerativeNet, InferenceNet
from seneva_vendor.functional import linear_gaussian_reconstruction_loss
from seneva_vendor.vectornet import VectorNetSubGraph


class SeNeVAAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.coordinate_scale = 10.0
        self.training_budget = 1000
        self.motion_encoder = VectorNetSubGraph(9, 128, 3)
        self.attention = nn.ModuleList([AttentionLayer(128, num_heads=2)])
        self.generator = GenerativeNet(128, 64, 3, 30, output_dim=2)
        self.inference = InferenceNet(128, 64, 30, 3, output_dim=2)
        self.register_buffer("training_steps", torch.zeros((), dtype=torch.long))

    def context(self, batch):
        observations = torch.where(batch.observation_mask, batch.observations, 0) / 10
        if batch.context_times is None:
            ages = observations.new_zeros(*observations.shape[:2], 1)
        else:
            ages = (batch.context_times - batch.context_times[:, -1:]).to(observations.dtype).unsqueeze(-1) / 60
        inputs = torch.cat((observations, batch.observation_mask.to(observations.dtype), ages), -1)
        cluster = torch.arange(batch.batch_size, device=inputs.device).repeat_interleave(batch.history_length)
        context, _ = self.motion_encoder(inputs.flatten(0, 1), cluster, cluster)
        context = context[:, None]
        for layer in self.attention:
            context = layer(context)
        return context[:, 0]

    def posterior_inputs(self, batch):
        indices = torch.arange(batch.horizon, device=batch.targets.device)[None]
        previous = torch.where(batch.target_mask, indices + 1, 0).cummax(1).values
        safe = torch.where(batch.target_mask[..., None], batch.targets, 0)
        extended = torch.cat((torch.zeros_like(safe[:, :1]), safe), 1)
        return extended.gather(1, previous[..., None].expand(-1, -1, 2)) / self.coordinate_scale

    def loss(self, batch, quality_labels=None, paired_batch=None):
        self.training_steps.add_(1)
        context = self.context(batch)
        targets = self.posterior_inputs(batch)
        proxy_phase = int(self.training_steps) > 0.8 * self.training_budget
        with torch.set_grad_enabled(not proxy_phase):
            q_mean, q_variance = self.inference.forward_s(context, targets)
            p_mean, p_variance = self.generator.forward_s(context)
            if int(self.training_steps) <= 0.4 * self.training_budget:
                p_variance = torch.ones_like(p_variance)
            mean, variance = self.generator.forward_y(q_mean, context)
            if int(self.training_steps) <= 0.4 * self.training_budget:
                variance = None
            increments = torch.diff(targets, dim=1, prepend=torch.zeros_like(targets[:, :1]))
            valid = batch.target_mask & torch.cat((torch.ones_like(batch.target_mask[:, :1]), batch.target_mask[:, :-1]), 1)
            rec = linear_gaussian_reconstruction_loss(increments, q_variance, mean, self.generator.emission_mean.weight[:, :64], variance)
            rec = (rec * valid).sum(-1).mean()
            difference = p_mean - q_mean[:, None]
            kl_terms = 0.5 * ((q_variance[:, None] + difference.square()) / p_variance + p_variance.log() - q_variance[:, None].log() - 1).sum(-1)
            component_kl = (kl_terms * batch.target_mask[:, None]).sum(-1)
            assignment = torch.softmax(-component_kl.detach(), -1)
            kl = (assignment * component_kl).sum(-1).mean()
        if proxy_phase:
            logits = self.inference.forward_z(context.detach())
            cross_entropy = -(assignment * logits.log_softmax(-1)).sum(-1)
            total = (0.25 * (1 - torch.exp(-cross_entropy)).square() * cross_entropy).mean()
        else:
            total = rec + (batch.batch_size / 100000) * kl
        return {"total": total, "predictive": rec, "latent_kl": kl}

    def forward(self, batch, samples=128):
        context = self.context(batch)
        mean, variance = self.generator.forward_s(context)
        probabilities = self.inference.forward_z(context).softmax(-1)
        mixture = torch.multinomial(probabilities, samples, replacement=True)
        rows = torch.arange(batch.batch_size, device=context.device)[:, None]
        states = mean[rows, mixture] + variance[rows, mixture].sqrt() * torch.randn_like(mean[rows, mixture])
        increments, emission_variance = self.generator.forward_y(states, context)
        means = increments.cumsum(-2) * self.coordinate_scale
        scales = emission_variance.cumsum(-2).sqrt() * self.coordinate_scale
        paths = (increments + emission_variance.sqrt() * torch.randn_like(increments)).cumsum(-2) * self.coordinate_scale
        return Prediction(means, paths, likelihood_scale=scales)
