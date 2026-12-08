from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    replicates: int


def paired_cluster_bootstrap(
    first: torch.Tensor,
    second: torch.Tensor,
    clusters: torch.Tensor,
    replicates: int = 10000,
    seed: int = 20260917,
    confidence: float = 0.95,
) -> BootstrapInterval:
    if first.shape != second.shape or first.shape != clusters.shape:
        raise ValueError("paired values and clusters must have the same shape")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    difference = (first - second).to(torch.float64).cpu()
    _, inverse = torch.unique(clusters.cpu(), return_inverse=True)
    cluster_count = int(inverse.max()) + 1
    sums = torch.zeros(cluster_count, dtype=torch.float64)
    counts = torch.zeros(cluster_count, dtype=torch.float64)
    sums.scatter_add_(0, inverse, difference)
    counts.scatter_add_(0, inverse, torch.ones_like(difference, dtype=torch.float64))
    generator = torch.Generator().manual_seed(seed)
    draws = []
    remaining = replicates
    while remaining:
        size = min(1000, remaining)
        indices = torch.randint(cluster_count, (size, cluster_count), generator=generator)
        draws.append(sums[indices].sum(dim=1) / counts[indices].sum(dim=1))
        remaining -= size
    distribution = torch.cat(draws)
    tail = (1 - confidence) / 2
    return BootstrapInterval(
        estimate=float(difference.mean()),
        lower=float(torch.quantile(distribution, tail)),
        upper=float(torch.quantile(distribution, 1 - tail)),
        confidence=confidence,
        replicates=replicates,
    )
