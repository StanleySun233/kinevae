import torch

from model.kine_centered_training import CenteredTrainingKine


class ChannelStateKine(CenteredTrainingKine):
    def _velocity_gain(self, velocity_error, position_gain):
        return 1 / (1 + torch.linalg.vector_norm(velocity_error, dim=-1) / 0.514444)
