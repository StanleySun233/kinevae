from __future__ import annotations

import torch


def binary_auroc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    positive = scores[labels.to(torch.bool)]
    negative = scores[~labels.to(torch.bool)]
    if not positive.numel() or not negative.numel():
        raise ValueError("AUROC requires positive and negative examples")
    comparison = positive[:, None] - negative[None]
    return ((comparison > 0).to(scores.dtype) + 0.5 * (comparison == 0).to(scores.dtype)).mean()


def binary_auprc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    labels = labels.to(torch.bool)
    if not labels.any() or labels.all():
        raise ValueError("AUPRC requires positive and negative examples")
    order = torch.argsort(scores, descending=True, stable=True)
    ranked = labels[order].to(scores.dtype)
    precision = torch.cumsum(ranked, dim=0) / torch.arange(
        1, ranked.numel() + 1, device=scores.device, dtype=scores.dtype
    )
    return (precision * ranked).sum() / ranked.sum()


def oracle_gain_recovery(
    baseline: torch.Tensor,
    learned: torch.Tensor,
    oracle: torch.Tensor,
) -> torch.Tensor:
    available = baseline - oracle
    if torch.any(available <= 0):
        raise ValueError("oracle must improve on the baseline")
    return (baseline - learned) / available


def correlation_did(
    diagonal_rho0: torch.Tensor,
    full_rho0: torch.Tensor,
    diagonal_rho8: torch.Tensor,
    full_rho8: torch.Tensor,
) -> torch.Tensor:
    advantage_rho0 = diagonal_rho0 - full_rho0
    advantage_rho8 = diagonal_rho8 - full_rho8
    return (advantage_rho8 - advantage_rho0).mean()


def quality_attribution(
    responsibilities: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    position_labels = (labels == 1) | (labels == 3)
    velocity_labels = (labels == 2) | (labels == 3)
    position_scores = responsibilities[:, 1] + responsibilities[:, 3]
    velocity_scores = responsibilities[:, 2] + responsibilities[:, 3]
    return {
        "position_auroc": float(binary_auroc(position_scores, position_labels)),
        "position_auprc": float(binary_auprc(position_scores, position_labels)),
        "velocity_auroc": float(binary_auroc(velocity_scores, velocity_labels)),
        "velocity_auprc": float(binary_auprc(velocity_scores, velocity_labels)),
    }


def motion_symmetric_kl(
    first_loc: torch.Tensor,
    first_scale: torch.Tensor,
    second_loc: torch.Tensor,
    second_scale: torch.Tensor,
) -> torch.Tensor:
    difference = (first_loc - second_loc).square()
    first_variance = first_scale.square()
    second_variance = second_scale.square()
    first_to_second = (
        torch.log(second_scale / first_scale)
        + (first_variance + difference) / (2 * second_variance)
        - 0.5
    ).sum(dim=-1)
    second_to_first = (
        torch.log(first_scale / second_scale)
        + (second_variance + difference) / (2 * first_variance)
        - 0.5
    ).sum(dim=-1)
    return 0.5 * (first_to_second + second_to_first)


def routing_effect(clean: dict, corrupted: dict) -> dict[str, float]:
    state_change = (
        corrupted["state_covariance_trace"] - clean["state_covariance_trace"]
    ).mean()
    motion_shift = motion_symmetric_kl(
        clean["motion_loc"],
        clean["motion_scale"],
        corrupted["motion_loc"],
        corrupted["motion_scale"],
    ).mean()
    return {
        "state_trace_change": float(state_change),
        "motion_symmetric_kl": float(motion_shift),
    }
