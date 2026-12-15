from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.distributions import StudentT


@dataclass(frozen=True)
class MonteCarloIntegrity:
    valid: bool
    nll_difference: float
    energy_relative_difference: float
    action: str


def energy_score(samples: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if samples.shape[0] != target.shape[0] or samples.shape[2:] != target.shape[1:]:
        raise ValueError("samples and targets must align as [B,S,H,2] and [B,H,2]")
    values = []
    for row in range(target.shape[0]):
        valid = mask[row]
        if not valid.any():
            continue
        sample_trajectory = samples[row, :, valid].reshape(samples.shape[1], -1)
        target_trajectory = target[row, valid].reshape(-1)
        data_term = torch.linalg.vector_norm(
            sample_trajectory - target_trajectory[None], dim=-1
        ).mean()
        sample_term = torch.cdist(sample_trajectory, sample_trajectory).mean()
        values.append(data_term - 0.5 * sample_term)
    if not values:
        raise ValueError("energy score requires at least one valid trajectory")
    return torch.stack(values).mean()


def mixture_nll(
    component_means: torch.Tensor,
    component_logits: torch.Tensor,
    scale: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if component_means.shape[0] != target.shape[0] or component_means.shape[2:] != target.shape[1:]:
        raise ValueError("component means and targets do not align")
    if component_logits.shape != component_means.shape[:2]:
        raise ValueError("component logits must match batch and component dimensions")
    log_scale = torch.log(scale)
    standardized = (target[:, None] - component_means) / scale
    log_density = -0.5 * standardized.square() - log_scale - 0.5 * math.log(2 * math.pi)
    log_density = log_density.sum(dim=-1)
    log_weight = torch.log_softmax(component_logits, dim=-1)
    mixture = torch.logsumexp(log_density + log_weight[..., None], dim=1)
    return -mixture[mask].mean()


def student_t_mixture_nll(
    component_means: torch.Tensor,
    component_logits: torch.Tensor,
    scale: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    degrees_of_freedom: float | torch.Tensor = 3.0,
) -> torch.Tensor:
    if component_logits.shape != component_means.shape[:2]:
        raise ValueError("component logits must match batch and component dimensions")
    distribution_df = (
        degrees_of_freedom.reshape(-1, 1, 1, 1)
        if isinstance(degrees_of_freedom, torch.Tensor)
        else degrees_of_freedom
    )
    log_density = StudentT(
        distribution_df,
        component_means,
        scale,
    ).log_prob(target[:, None]).sum(dim=-1)
    log_weight = torch.log_softmax(component_logits, dim=-1)
    mixture = torch.logsumexp(log_density + log_weight[..., None], dim=1)
    return -mixture[mask].mean()


def coverage_error(
    samples: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    level: float,
) -> torch.Tensor:
    if not 0 < level < 1:
        raise ValueError("coverage level must lie strictly between zero and one")
    tail = (1 - level) / 2
    lower = torch.quantile(samples, tail, dim=1)
    upper = torch.quantile(samples, 1 - tail, dim=1)
    covered = (target >= lower) & (target <= upper) & mask[..., None]
    empirical = covered.sum().to(samples.dtype) / (mask.sum() * target.shape[-1])
    return (empirical - level).abs()


def monte_carlo_integrity(
    standard_nll: float,
    high_budget_nll: float,
    standard_energy: float,
    high_budget_energy: float,
    nll_tolerance: float = 0.01,
    energy_relative_tolerance: float = 0.01,
) -> MonteCarloIntegrity:
    nll_difference = abs(standard_nll - high_budget_nll)
    energy_difference = abs(standard_energy - high_budget_energy) / max(
        abs(high_budget_energy), torch.finfo(torch.float64).eps
    )
    valid = nll_difference <= nll_tolerance and energy_difference <= energy_relative_tolerance
    return MonteCarloIntegrity(
        valid=valid,
        nll_difference=nll_difference,
        energy_relative_difference=energy_difference,
        action="measurement_usable" if valid else "increase_budget_for_all_models",
    )
