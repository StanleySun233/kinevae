import torch
from torch.distributions import Normal, StudentT, kl_divergence

from kine_initialization import FirstObservedKine
from ais_rvae.contracts import Prediction


class AvailabilityKine(FirstObservedKine):
    def availability_factors(self, batch, q):
        masks = batch.observation_mask
        position_seen = masks[:, :, :2].all(-1).long().cummax(1).values.bool()
        velocity_seen = masks[:, :, 2:].all(-1).long().cummax(1).values.bool()
        usable = masks[:, 1:].all(-1) & position_seen[:, :-1] & velocity_seen[:, :-1]
        reliability = usable.float().mean(-1)
        a = self.latent_temperature_factor(q)
        c = self.innovation_calibration_factor(q)
        return ((reliability * a.square() + 1 - reliability).sqrt(),
                (reliability * c.square() + 1 - reliability).sqrt())

    def distribution_inputs(self, batch):
        state, base = self._base(batch)
        representation = self._representation(batch)
        q = self.observation_innovation(batch)
        u = self.velocity_innovation(batch)
        a, c = self.availability_factors(batch, q)
        scale = self.likelihood_scale(representation, state, q, u)
        scale = scale * (c / self.innovation_calibration_factor(q))[:, None, None]
        return state, base, representation, a, scale

    def forward(self, batch, samples=128):
        state, base, representation, a, scale = self.distribution_inputs(batch)
        prior = self.prior(representation)
        latent = prior.loc[:, None] + prior.scale[:, None] * a[:, None, None] * torch.randn(
            batch.batch_size, samples, self.latent_dim, device=prior.loc.device, dtype=prior.loc.dtype)
        state_samples = state[:, None].expand(-1, samples, -1)
        offsets = self.decode(state_samples, latent, representation, self._query_offsets(batch))
        means = base[:, None] + offsets - offsets.mean(dim=1, keepdim=True)
        draws = StudentT(self.student_t_df, means, scale[:, None]).rsample()
        return Prediction(component_means=means, samples=draws,
                          likelihood_scale=scale[:, None].expand(-1, samples, -1, -1),
                          motion_loc=prior.loc, motion_scale=prior.scale, state_samples=state_samples,
                          likelihood_family='student_t', likelihood_degrees_of_freedom=self.student_t_df)

    def loss(self, batch, quality_labels=None, paired_batch=None):
        state, base, representation, a, scale = self.distribution_inputs(batch)
        prior = self.prior(representation)
        posterior = self.recognition(representation, batch.targets - base, batch.target_mask)
        p = Normal(prior.loc, prior.scale * a[:, None])
        q = Normal(posterior.loc, posterior.scale * a[:, None])
        latent = q.rsample()[:, None]
        mean = base + self.decode(state[:, None], latent, representation, self._query_offsets(batch))[:, 0]
        nll = -StudentT(self.student_t_df, mean, scale).log_prob(batch.targets).sum(-1)
        predictive = nll[batch.target_mask].mean()
        latent_kl = kl_divergence(q, p).sum(-1).mean()
        if self.variant == 'base_kl':
            latent_kl = kl_divergence(posterior, prior).sum(-1).mean()
        point_error = torch.linalg.vector_norm(mean-batch.targets, dim=-1)[batch.target_mask].mean()
        return {'total':predictive+self.beta*latent_kl+self.point_weight*point_error,
                'predictive':predictive, 'latent_kl':latent_kl,
                'counterfactual':predictive.new_zeros(()), 'point_error':point_error}
