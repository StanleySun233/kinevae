from __future__ import annotations

from itertools import islice
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import nn

from ais_rvae.contracts import ModelBatch, Prediction
from ais_rvae.evaluation.conditions import select_batch
from ais_rvae.evaluation.probabilistic import mixture_nll, student_t_mixture_nll
from ais_rvae.runtime.trainer import _move_batch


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


def summarize_prediction(
    prediction: Prediction,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
) -> dict[str, float]:
    scores = prediction_scores(prediction, targets, target_mask)
    return {key: float(value.mean()) for key, value in scores.items()}


def _route_conditioned_errors(
    prediction: Prediction,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor | None:
    components = prediction.component_means
    if (
        prediction.component_logits is None
        or components.shape[1] % 4
        or prediction.filter_output is None
        or prediction.filter_output.component_means is None
    ):
        return None
    routes = components.reshape(components.shape[0], 4, -1, *components.shape[2:]).mean(dim=2)
    point_targets = torch.where(target_mask[..., None], targets, torch.zeros_like(targets))
    distances = torch.linalg.vector_norm(routes - point_targets[:, None], dim=-1)
    return (distances * target_mask[:, None]).sum(dim=-1) / target_mask.sum(dim=-1, keepdim=True)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: Iterable[ModelBatch],
    device: torch.device | str,
    samples: int = 128,
    maximum_batches: int | None = None,
    prediction_path: Path | None = None,
    batch_transform: Callable[[ModelBatch], ModelBatch] | None = None,
    batch_selector: Callable[[ModelBatch], torch.Tensor] | None = None,
) -> dict[str, float]:
    model.eval()
    device = torch.device(device)
    batches = loader if maximum_batches is None else islice(loader, maximum_batches)
    collected: dict[str, list[torch.Tensor]] = {}
    metadata: dict[str, list[torch.Tensor]] = {}
    for batch in batches:
        moved = _move_batch(batch, device)
        if batch_transform is not None:
            moved = batch_transform(moved)
        if batch_selector is not None:
            mask = batch_selector(moved)
            if not mask.any():
                continue
            moved = select_batch(moved, mask)
        prediction = model(moved, samples=samples)
        scores = prediction_scores(prediction, moved.targets, moved.target_mask)
        for key, value in scores.items():
            collected.setdefault(key, []).append(value.cpu())
        for key in (
            "example_ids",
            "track_indices",
            "cluster_indices",
            "region_indices",
            "file_indices",
        ):
            value = getattr(moved, key)
            if value is not None:
                metadata.setdefault(key, []).append(value.cpu())
        if prediction.filter_output is not None:
            responsibilities = prediction.filter_output.responsibilities[:, -1]
            alarm = 1 - responsibilities[:, 0]
            metadata.setdefault("quality_alarm", []).append(alarm.cpu())
            metadata.setdefault("quality_responsibilities", []).append(
                responsibilities.cpu()
            )
            router_logits = prediction.filter_output.mode_logits
            router_probabilities = (
                torch.softmax(router_logits[:, -1], dim=-1)
                if router_logits is not None
                else responsibilities
            )
            metadata.setdefault("router_probabilities", []).append(
                router_probabilities.cpu()
            )
            state_trace = torch.diagonal(
                prediction.filter_output.covariances[:, -1], dim1=-2, dim2=-1
            ).sum(dim=-1)
            metadata.setdefault("state_covariance_trace", []).append(
                state_trace.cpu()
            )
            anchors = prediction.filter_output.component_means
            if anchors is not None:
                metadata.setdefault("routed_component_anchors", []).append(
                    anchors[:, -1].cpu()
                )
            route_errors = _route_conditioned_errors(
                prediction, moved.targets, moved.target_mask
            )
            if route_errors is not None:
                metadata.setdefault("route_conditioned_errors", []).append(
                    route_errors.cpu()
                )
        if prediction.motion_loc is not None:
            metadata.setdefault("motion_loc", []).append(prediction.motion_loc.cpu())
        if prediction.motion_scale is not None:
            metadata.setdefault("motion_scale", []).append(prediction.motion_scale.cpu())
        if moved.quality_labels is not None:
            labels = moved.quality_labels[:, -1]
            metadata.setdefault("quality_labels", []).append(labels.cpu())
            metadata.setdefault("quality_label_mask", []).append((labels >= 0).cpu())
    if not collected:
        raise ValueError("evaluation loader is empty")
    score_tensors = {key: torch.cat(value) for key, value in collected.items()}
    metadata_tensors = {key: torch.cat(value) for key, value in metadata.items()}
    if prediction_path is not None:
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"scores": score_tensors, **metadata_tensors}, prediction_path)
    return {key: float(value.mean()) for key, value in score_tensors.items()}
