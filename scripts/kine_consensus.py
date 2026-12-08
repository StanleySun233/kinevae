import torch
from torch.distributions import Normal, StudentT, kl_divergence

from ais_rvae.contracts import Prediction
from kine_centered_training import trajectory_mixture_nll
from kine_channel_state import ChannelStateKine


class ConsensusKine(ChannelStateKine):
    def consensus_path(self, batch, state=None, representation=None, prior=None):
        if self.variant == 'wo_consensus':
            if state is None:
                state, _ = self._base(batch)
            return state.new_zeros(batch.batch_size, self.horizon, 2)
        if state is None or representation is None or prior is None:
            state, _ = self._base(batch)
            representation = self._representation(batch)
            prior = self.prior(representation)
        return self.decode(
            state[:, None], prior.loc[:, None], representation, self._query_offsets(batch)
        )[:, 0]

    def _component_means(self, batch, state, base, representation, prior, latent):
        consensus = self.consensus_path(batch, state, representation, prior)
        if self.variant == 'wo_diversity':
            offsets = consensus[:, None].new_zeros(
                batch.batch_size, latent.shape[1], self.horizon, 2
            )
        else:
            offsets = self.decode(
                state[:, None].expand(-1, latent.shape[1], -1), latent,
                representation, self._query_offsets(batch),
            )
        return base[:, None] + consensus[:, None] + offsets - offsets.mean(dim=1, keepdim=True)

    def forward(self, batch, samples=128):
        state, base, representation, a, scale = self.distribution_inputs(batch)
        prior = self.prior(representation)
        latent = prior.loc[:, None] + prior.scale[:, None] * a[:, None, None] * torch.randn(
            batch.batch_size, samples, self.latent_dim, device=prior.loc.device, dtype=prior.loc.dtype
        )
        means = self._component_means(batch, state, base, representation, prior, latent)
        draws = StudentT(self.student_t_df, means, scale[:, None]).rsample()
        return Prediction(
            component_means=means, samples=draws,
            likelihood_scale=scale[:, None].expand(-1, samples, -1, -1),
            motion_loc=prior.loc, motion_scale=prior.scale,
            state_samples=state[:, None].expand(-1, samples, -1),
            likelihood_family='student_t', likelihood_degrees_of_freedom=self.student_t_df,
        )

    def loss(self, batch, quality_labels=None, paired_batch=None):
        count = 128
        state, base, representation, a, scale = self.distribution_inputs(batch)
        prior = self.prior(representation)
        posterior = self.recognition(representation, batch.targets-base, batch.target_mask)
        p = Normal(prior.loc, prior.scale * a[:, None])
        q = Normal(posterior.loc, posterior.scale * a[:, None])
        latent = q.rsample((count,)).transpose(0, 1)
        means = self._component_means(batch, state, base, representation, prior, latent)
        horizons = batch.target_mask.sum(-1)
        predictive = (trajectory_mixture_nll(
            means, scale, batch.targets, batch.target_mask, self.student_t_df
        ) / horizons).mean()
        latent_kl = (count * kl_divergence(q, p).sum(-1) / horizons).mean()
        if self.variant == 'base_kl':
            latent_kl = (count * kl_divergence(posterior, prior).sum(-1) / horizons).mean()
        point_error = torch.linalg.vector_norm(means.mean(1)-batch.targets, dim=-1)[batch.target_mask].mean()
        return {
            'total': predictive + self.beta * latent_kl + self.point_weight * point_error,
            'predictive': predictive, 'latent_kl': latent_kl,
            'counterfactual': predictive.new_zeros(()), 'point_error': point_error,
        }
