from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VarianceTerms:
    state: torch.Tensor
    motion: torch.Tensor
    decoder: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.state + self.motion + self.decoder


@dataclass(frozen=True)
class IntegrityResult:
    valid: bool
    relative_residual: float
    tolerance: float


def nested_variance_terms(
    conditional_means: torch.Tensor,
    decoder_variance: torch.Tensor,
) -> VarianceTerms:
    if conditional_means.ndim != 5 or conditional_means.shape[-1] != 2:
        raise ValueError("conditional means must have shape [B,S_state,S_motion,H,2]")
    state_means = conditional_means.mean(dim=2)
    state_centered = state_means - state_means.mean(dim=1, keepdim=True)
    state = torch.einsum("bshd,bshe->bhde", state_centered, state_centered)
    state = state / conditional_means.shape[1]
    motion_centered = conditional_means - conditional_means.mean(dim=2, keepdim=True)
    motion = torch.einsum("bsmhd,bsmhe->bhde", motion_centered, motion_centered)
    motion = motion / (conditional_means.shape[1] * conditional_means.shape[2])
    decoder = torch.diag_embed(decoder_variance).unsqueeze(0).expand(
        conditional_means.shape[0], -1, -1, -1
    )
    return VarianceTerms(state, motion, decoder)


def sample_covariance(samples: torch.Tensor) -> torch.Tensor:
    if samples.ndim != 4 or samples.shape[-1] != 2:
        raise ValueError("samples must have shape [B,S,H,2]")
    centered = samples - samples.mean(dim=1, keepdim=True)
    return torch.einsum("bshd,bshe->bhde", centered, centered) / samples.shape[1]


def variance_integrity(
    decomposed_covariance: torch.Tensor,
    independent_covariance: torch.Tensor,
    tolerance: float = 0.05,
) -> IntegrityResult:
    difference = torch.linalg.matrix_norm(
        decomposed_covariance - independent_covariance, ord="fro", dim=(-2, -1)
    )
    reference = torch.linalg.matrix_norm(
        independent_covariance, ord="fro", dim=(-2, -1)
    ).clamp_min(torch.finfo(independent_covariance.dtype).eps)
    residual = float((difference / reference).mean())
    return IntegrityResult(residual <= tolerance, residual, tolerance)


def decomposition_against_samples(
    terms: VarianceTerms,
    independent_samples: torch.Tensor,
    tolerance: float = 0.05,
) -> IntegrityResult:
    return variance_integrity(terms.total, sample_covariance(independent_samples), tolerance)


def component_trace_change(
    standard: VarianceTerms,
    high_budget: VarianceTerms,
) -> dict[str, torch.Tensor]:
    total_trace = torch.diagonal(high_budget.total, dim1=-2, dim2=-1).sum(-1).mean().clamp_min(1e-8)
    return {
        name: (
            torch.diagonal(getattr(standard, name), dim1=-2, dim2=-1).sum(-1)
            - torch.diagonal(getattr(high_budget, name), dim1=-2, dim2=-1).sum(-1)
        ).abs().mean()
        / total_trace
        for name in ("state", "motion", "decoder")
    }
