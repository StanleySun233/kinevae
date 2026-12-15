import torch

from model.kine_ablation import KineAblation


class FirstObservedKine(KineAblation):
    def _velocity_gain(self, velocity_error, position_gain):
        return position_gain

    def _scan_observed(self, batch, use_missing_scale):
        observations = batch.observations.float()
        masks = batch.observation_mask
        position_seen = masks[:, 0, :2].all(-1)
        velocity_seen = masks[:, 0, 2:].all(-1)
        position = torch.where(position_seen[:, None], observations[:, 0, :2], 0.0)
        velocity = torch.where(velocity_seen[:, None], observations[:, 0, 2:], 0.0)
        total = observations.new_zeros(batch.batch_size)
        velocity_total = torch.zeros_like(total)
        position_total = torch.zeros_like(total)
        count = torch.zeros_like(total)
        scale = observations.new_full((batch.batch_size,), self.innovation_scale)
        if use_missing_scale and self.missing_scale is not None:
            scale = torch.where((~masks).any(dim=(1, 2)), self.missing_scale, scale)
        for step in range(1, batch.history_length):
            delta = (batch.context_times[:, step] - batch.context_times[:, step - 1]).to(position).clamp_min(0)
            predicted = position + delta[:, None] * velocity
            position_error = observations[:, step, :2] - predicted
            velocity_error = observations[:, step, 2:] - velocity
            valid = masks[:, step].all(-1) & position_seen & velocity_seen
            p = torch.linalg.vector_norm(position_error, dim=-1) / self.innovation_scale
            v = torch.linalg.vector_norm(velocity_error, dim=-1) / 0.514444
            discrepancy = torch.sqrt((position_error / self.innovation_scale).square().sum(-1)
                                     + (velocity_error / 0.514444).square().sum(-1))
            total = total + torch.where(valid, discrepancy, 0.0)
            position_total = position_total + torch.where(valid, p, 0.0)
            velocity_total = velocity_total + torch.where(valid, v, 0.0)
            count = count + valid.to(count)
            gain = 1 / (1 + torch.linalg.vector_norm(position_error, dim=-1) / scale)
            velocity_gain = self._velocity_gain(velocity_error, gain)
            position_valid = masks[:, step, :2].all(-1)
            velocity_valid = masks[:, step, 2:].all(-1)
            updated_position = torch.where(position_seen[:, None], predicted + gain[:, None] * position_error,
                                           observations[:, step, :2])
            updated_velocity = torch.where(velocity_seen[:, None], velocity_gain[:, None] * observations[:, step, 2:]
                                           + (1 - velocity_gain[:, None]) * velocity, observations[:, step, 2:])
            position = torch.where(position_valid[:, None], updated_position,
                                   torch.where(position_seen[:, None], predicted, 0.0))
            velocity = torch.where(velocity_valid[:, None], updated_velocity, velocity)
            position_seen = position_seen | position_valid
            velocity_seen = velocity_seen | velocity_valid
        q = total / count.clamp_min(1)
        u = (velocity_total / count.clamp_min(1)) / (1 + position_total / count.clamp_min(1))
        return torch.cat((position, velocity), -1), q, u

    def adaptive_state(self, batch):
        if self.variant == 'wo_anchor':
            return super().adaptive_state(batch)
        return self._scan_observed(batch, True)[0]

    def observation_innovation(self, batch):
        return self._scan_observed(batch, True)[1]

    def velocity_innovation(self, batch):
        return self._scan_observed(batch, False)[2]
