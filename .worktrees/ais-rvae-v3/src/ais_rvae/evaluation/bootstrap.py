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
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    distribution = paired_cluster_bootstrap_distribution(
        first,
        second,
        clusters,
        replicates=replicates,
        seed=seed,
    )
    difference = (first - second).to(torch.float64).cpu()
    tail = (1 - confidence) / 2
    return BootstrapInterval(
        estimate=float(difference.mean()),
        lower=float(torch.quantile(distribution, tail)),
        upper=float(torch.quantile(distribution, 1 - tail)),
        confidence=confidence,
        replicates=replicates,
    )


def paired_cluster_bootstrap_distribution(
    first: torch.Tensor,
    second: torch.Tensor,
    clusters: torch.Tensor,
    replicates: int = 10000,
    seed: int = 20260917,
) -> torch.Tensor:
    if first.shape != second.shape or first.shape != clusters.shape:
        raise ValueError("paired values and clusters must have the same shape")
    if replicates <= 0:
        raise ValueError("replicates must be positive")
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
    return distribution


def paired_cluster_bootstrap_macro_distribution(
    first_values: list[torch.Tensor],
    second_values: list[torch.Tensor],
    cluster_values: list[torch.Tensor],
    replicates: int = 10000,
    seed: int = 20260917,
) -> torch.Tensor:
    if not first_values or len(first_values) != len(second_values) or len(first_values) != len(cluster_values):
        raise ValueError("macro bootstrap inputs must have the same nonzero length")
    differences = []
    all_clusters = []
    for first, second, clusters in zip(first_values, second_values, cluster_values):
        if first.shape != second.shape or first.shape != clusters.shape:
            raise ValueError("paired values and clusters must have the same shape")
        differences.append((first - second).to(torch.float64).cpu())
        all_clusters.append(clusters.to(torch.int64).cpu())
    unique_clusters = torch.unique(torch.cat(all_clusters))
    sums = torch.zeros((len(differences), unique_clusters.numel()), dtype=torch.float64)
    counts = torch.zeros_like(sums)
    for row, (difference, clusters) in enumerate(zip(differences, all_clusters)):
        indices = torch.searchsorted(unique_clusters, clusters)
        sums[row].scatter_add_(0, indices, difference)
        counts[row].scatter_add_(0, indices, torch.ones_like(difference, dtype=torch.float64))
    generator = torch.Generator().manual_seed(seed)
    draws = []
    remaining = replicates
    while remaining:
        size = min(1000, remaining)
        indices = torch.randint(unique_clusters.numel(), (size, unique_clusters.numel()), generator=generator)
        sampled_sums = sums[:, indices].sum(dim=2)
        sampled_counts = counts[:, indices].sum(dim=2).clamp_min(1)
        draws.append((sampled_sums / sampled_counts).mean(dim=0))
        remaining -= size
    return torch.cat(draws)
