from __future__ import annotations


import torch

from ais_rvae.contracts import Prediction
from ais_rvae.evaluation.probabilistic import mixture_nll, student_t_mixture_nll


def prediction_scores(
    prediction: Prediction,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if prediction.likelihood_scale is None:
        raise ValueError("prediction scores require likelihood scale")
    samples = prediction.predictive_samples
    means = prediction.component_means
    scale = prediction.likelihood_scale
    mean = prediction.predictive_mean()
    point_targets = torch.where(target_mask[..., None], targets, torch.zeros_like(targets))
    distances = torch.linalg.vector_norm(mean - point_targets, dim=-1)
    counts = target_mask.sum(dim=1)
    ade_values = (distances * target_mask).sum(dim=1) / counts
    horizon = torch.arange(target_mask.shape[1], device=target_mask.device)
    last = torch.where(target_mask, horizon[None], -1).max(dim=1).values
    rows = torch.arange(targets.shape[0], device=targets.device)
    fde_values = torch.linalg.vector_norm(mean[rows, last] - point_targets[rows, last], dim=-1)
    energy_values = []
    for row in range(targets.shape[0]):
        valid = target_mask[row]
        trajectories = samples[row, :, valid].reshape(samples.shape[1], -1)
        target = targets[row, valid].reshape(-1)
        data_term = torch.linalg.vector_norm(trajectories - target[None], dim=-1).mean()
        sample_term = torch.cdist(trajectories, trajectories).mean()
        energy_values.append(data_term - 0.5 * sample_term)
    logits = prediction.component_logits
    if logits is None:
        logits = means.new_zeros(means.shape[:2])
    def _nll_for_row(row: int) -> torch.Tensor:
        row_scale = (
            scale[row : row + 1]
            if scale.ndim == 4 and scale.shape[0] == means.shape[0]
            else scale
        )
        if prediction.likelihood_family == "student_t":
            degrees_of_freedom = prediction.likelihood_degrees_of_freedom
            if isinstance(degrees_of_freedom, torch.Tensor) and degrees_of_freedom.ndim > 0:
                degrees_of_freedom = degrees_of_freedom[row : row + 1]
            return student_t_mixture_nll(
                means[row : row + 1],
                logits[row : row + 1],
                row_scale,
                targets[row : row + 1],
                target_mask[row : row + 1],
                degrees_of_freedom=degrees_of_freedom,
            )
        return mixture_nll(
            means[row : row + 1],
            logits[row : row + 1],
            row_scale,
            targets[row : row + 1],
            target_mask[row : row + 1],
        )

    nll_values = torch.stack([_nll_for_row(row) for row in range(targets.shape[0])])
    coverage_values = {}
    for level in (0.8, 0.95):
        tail = (1 - level) / 2
        lower = torch.quantile(samples, tail, dim=1)
        upper = torch.quantile(samples, 1 - tail, dim=1)
        covered = (targets >= lower) & (targets <= upper) & target_mask[..., None]
        empirical = covered.sum(dim=(1, 2)) / (counts * targets.shape[-1])
        coverage_values[f"CoverageError{int(level * 100)}"] = (empirical - level).abs()
    return {
        "ADE": ade_values,
        "FDE": fde_values,
        "EnergyScore": torch.stack(energy_values),
        "NLL": nll_values,
        **coverage_values,
    }
