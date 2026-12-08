from __future__ import annotations

from dataclasses import dataclass

import torch


def _require_shape(name: str, tensor: torch.Tensor, rank: int, width: int | None = None) -> None:
    if tensor.ndim != rank or (width is not None and tensor.shape[-1] != width):
        suffix = f" with final width {width}" if width is not None else ""
        raise ValueError(f"{name} must have rank {rank}{suffix}; received {tuple(tensor.shape)}")


@dataclass(frozen=True)
class ModelBatch:
    observations: torch.Tensor
    targets: torch.Tensor
    observation_mask: torch.Tensor
    target_mask: torch.Tensor
    context_times: torch.Tensor | None = None
    example_ids: torch.Tensor | None = None
    query_offsets: torch.Tensor | None = None
    quality_labels: torch.Tensor | None = None
    track_indices: torch.Tensor | None = None
    cluster_indices: torch.Tensor | None = None
    region_indices: torch.Tensor | None = None
    file_indices: torch.Tensor | None = None

    def __post_init__(self) -> None:
        _require_shape("observations", self.observations, 3, 4)
        _require_shape("targets", self.targets, 3, 2)
        _require_shape("observation mask", self.observation_mask, 3, 4)
        _require_shape("target mask", self.target_mask, 2)
        if self.observations.shape[:2] != self.observation_mask.shape[:2]:
            raise ValueError("observation mask dimensions must match observations")
        if self.targets.shape[:2] != self.target_mask.shape:
            raise ValueError("target mask dimensions must match targets")
        if self.observations.shape[0] != self.targets.shape[0]:
            raise ValueError("observations and targets must share the batch dimension")
        if self.context_times is not None and self.context_times.shape != self.observations.shape[:2]:
            raise ValueError("context times must match batch and history dimensions")
        if self.example_ids is not None and self.example_ids.shape != self.observations.shape[:1]:
            raise ValueError("example ids must match the batch dimension")
        if self.query_offsets is not None:
            valid_shape = self.query_offsets.shape == self.targets.shape[:2] or self.query_offsets.shape == self.targets.shape[1:2]
            if not valid_shape:
                raise ValueError("query offsets must have shape [H] or [B,H]")
        if self.quality_labels is not None and self.quality_labels.shape != self.observations.shape[:2]:
            raise ValueError("quality labels must match batch and history dimensions")
        for name, value in (
            ("track indices", self.track_indices),
            ("cluster indices", self.cluster_indices),
            ("region indices", self.region_indices),
            ("file indices", self.file_indices),
        ):
            if value is not None and value.shape != self.observations.shape[:1]:
                raise ValueError(f"{name} must match the batch dimension")

    @property
    def batch_size(self) -> int:
        return self.observations.shape[0]

    @property
    def history_length(self) -> int:
        return self.observations.shape[1]

    @property
    def horizon(self) -> int:
        return self.targets.shape[1]


@dataclass(frozen=True)
class FilterOutput:
    means: torch.Tensor
    covariances: torch.Tensor
    responsibilities: torch.Tensor
    component_means: torch.Tensor | None = None
    component_covariances: torch.Tensor | None = None
    mode_logits: torch.Tensor | None = None
    log_evidence: torch.Tensor | None = None

    def __post_init__(self) -> None:
        _require_shape("filter means", self.means, 3, 4)
        _require_shape("filter covariances", self.covariances, 4, 4)
        _require_shape("filter responsibilities", self.responsibilities, 3, 4)
        if self.covariances.shape[-2] != 4:
            raise ValueError("filter covariances must contain 4 by 4 matrices")
        if self.means.shape[:2] != self.covariances.shape[:2]:
            raise ValueError("filter means and covariances must share batch and time dimensions")
        if self.means.shape[:2] != self.responsibilities.shape[:2]:
            raise ValueError("filter means and responsibilities must share batch and time dimensions")


@dataclass(frozen=True)
class Prediction:
    component_means: torch.Tensor
    samples: torch.Tensor
    likelihood_scale: torch.Tensor | None = None
    component_logits: torch.Tensor | None = None
    filter_output: FilterOutput | None = None
    motion_loc: torch.Tensor | None = None
    motion_scale: torch.Tensor | None = None
    state_samples: torch.Tensor | None = None
    likelihood_family: str = "gaussian"
    likelihood_degrees_of_freedom: float | torch.Tensor = 3.0

    def __post_init__(self) -> None:
        _require_shape("component means", self.component_means, 4, 2)
        _require_shape("prediction samples", self.samples, 4, 2)
        if self.component_means.shape[0] != self.samples.shape[0]:
            raise ValueError("component means and samples must share the batch dimension")
        if self.component_means.shape[2] != self.samples.shape[2]:
            raise ValueError("component means and samples must share the horizon")
        if (
            self.component_logits is not None
            and self.component_logits.shape != self.component_means.shape[:2]
        ):
            raise ValueError("component logits must match batch and component dimensions")
        if self.likelihood_family not in {"gaussian", "student_t"}:
            raise ValueError("unsupported likelihood family")
        degrees_of_freedom = self.likelihood_degrees_of_freedom
        if isinstance(degrees_of_freedom, torch.Tensor):
            if not torch.isfinite(degrees_of_freedom).all() or not (degrees_of_freedom > 0).all():
                raise ValueError("likelihood degrees of freedom must be positive")
        elif degrees_of_freedom <= 0:
            raise ValueError("likelihood degrees of freedom must be positive")

    @property
    def component_mean(self) -> torch.Tensor:
        return self.component_means

    @property
    def predictive_samples(self) -> torch.Tensor:
        return self.samples

    def predictive_mean(self) -> torch.Tensor:
        if self.component_logits is None:
            return self.component_means.mean(dim=1)
        weights = torch.softmax(self.component_logits, dim=-1)
        return (weights[..., None, None] * self.component_means).sum(dim=1)
