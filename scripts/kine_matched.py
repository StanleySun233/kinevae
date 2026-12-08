import torch
from torch.distributions import StudentT

from kine_channel_state import ChannelStateKine
from ais_rvae.contracts import Prediction


class SupportBlindKine(ChannelStateKine):
    def availability_factors(self, batch, q):
        return self.latent_temperature_factor(q), self.innovation_calibration_factor(q)


class AnchorStudentT(ChannelStateKine):
    def __init__(self):
        super().__init__('wo_pair')
        for name in ('future_encoder', 'prior_head', 'recognition_head',
                     'decoder_initial', 'decoder_cell', 'residual_increment',
                     'residual_gate', 'raw_likelihood_scale'):
            delattr(self, name)

    def forward(self, batch, samples=128):
        _, base, _, _, scale = self.distribution_inputs(batch)
        means = base[:, None]
        draws = StudentT(self.student_t_df, means, scale[:, None]).rsample((samples,))
        draws = draws.squeeze(2).transpose(0, 1)
        return Prediction(means, draws, likelihood_scale=scale[:, None],
                          likelihood_family='student_t',
                          likelihood_degrees_of_freedom=self.student_t_df)

    def loss(self, batch, quality_labels=None, paired_batch=None):
        _, base, _, _, scale = self.distribution_inputs(batch)
        targets = torch.where(batch.target_mask[..., None], batch.targets, base)
        log_density = StudentT(self.student_t_df, base, scale).log_prob(targets).sum(-1)
        per_window = -(log_density * batch.target_mask).sum(-1) / batch.target_mask.sum(-1)
        loss = per_window.mean()
        return {'total': loss, 'predictive': loss}


def observation_support(batch):
    masks = batch.observation_mask
    position_seen = masks[:, :, :2].all(-1).long().cummax(1).values.bool()
    velocity_seen = masks[:, :, 2:].all(-1).long().cummax(1).values.bool()
    usable = masks[:, 1:].all(-1) & position_seen[:, :-1] & velocity_seen[:, :-1]
    return usable.float().mean(-1)


def interval_scores(prediction, batch):
    samples = prediction.predictive_samples
    mask = batch.target_mask
    count = mask.sum(-1)
    scores = {'ValidHorizons': count}
    for level in (0.5, 0.8, 0.95):
        tail = (1 - level) / 2
        lower = torch.quantile(samples, tail, dim=1)
        upper = torch.quantile(samples, 1 - tail, dim=1)
        covered = (batch.targets >= lower) & (batch.targets <= upper)
        width = upper - lower
        suffix = str(round(level * 100))
        scores['Coverage' + suffix] = (covered & mask[..., None]).sum((1, 2)) / (2 * count)
        scores['Width' + suffix] = (width * mask[..., None]).sum((1, 2)) / (2 * count)
        for coordinate, name in enumerate(('East', 'North')):
            scores['Coverage' + suffix + name] = (covered[..., coordinate] & mask).sum(-1) / count
    return scores
