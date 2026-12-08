import math

import torch
from torch.distributions import Normal, StudentT, kl_divergence

from kine_availability import AvailabilityKine


def trajectory_mixture_nll(means, scale, targets, mask, degrees_of_freedom):
    log_density = StudentT(degrees_of_freedom, means, scale[:, None]).log_prob(targets[:, None]).sum(-1)
    component_log_density = torch.where(mask[:, None], log_density, 0.0).sum(-1)
    return math.log(means.shape[1]) - torch.logsumexp(component_log_density, dim=1)


class CenteredTrainingKine(AvailabilityKine):
    def loss(self, batch, quality_labels=None, paired_batch=None):
        count = 128
        state, base, representation, a, scale = self.distribution_inputs(batch)
        prior = self.prior(representation)
        posterior = self.recognition(representation, batch.targets-base, batch.target_mask)
        p = Normal(prior.loc, prior.scale * a[:, None])
        q = Normal(posterior.loc, posterior.scale * a[:, None])
        latent = q.rsample((count,)).transpose(0, 1)
        offsets = self.decode(state[:, None].expand(-1,count,-1), latent, representation, self._query_offsets(batch))
        means = base[:, None] + offsets - offsets.mean(dim=1, keepdim=True)
        horizons = batch.target_mask.sum(-1)
        predictive = (trajectory_mixture_nll(means,scale,batch.targets,batch.target_mask,self.student_t_df)/horizons).mean()
        latent_kl = (count*kl_divergence(q,p).sum(-1)/horizons).mean()
        if self.variant == 'base_kl':
            latent_kl = (count*kl_divergence(posterior,prior).sum(-1)/horizons).mean()
        point_error = torch.linalg.vector_norm(means.mean(1)-batch.targets,dim=-1)[batch.target_mask].mean()
        return {'total':predictive+self.beta*latent_kl+self.point_weight*point_error,
                'predictive':predictive, 'latent_kl':latent_kl,
                'counterfactual':predictive.new_zeros(()), 'point_error':point_error}
