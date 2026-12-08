from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ais_rvae.contracts import FilterOutput
from ais_rvae.models.process import white_acceleration_covariance
from ais_rvae.models.quality_filter import (
    QualityStateFilter,
    exact_quality_update,
    moment_match,
)


def _routing_log_weights(logits: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "full":
        return F.log_softmax(logits, dim=-1)
    if mode == "binary":
        nominal = F.logsigmoid(-logits)
        degraded = F.logsigmoid(logits)
        return torch.stack(
            (
                nominal[:, 0] + nominal[:, 1],
                degraded[:, 0] + nominal[:, 1],
                nominal[:, 0] + degraded[:, 1],
                degraded[:, 0] + degraded[:, 1],
            ),
            dim=-1,
        )
    absent = logits.new_full((logits.shape[0],), -torch.inf)
    if mode == "global":
        return torch.stack(
            (F.logsigmoid(-logits[:, 0]), absent, absent, F.logsigmoid(logits[:, 0])),
            dim=-1,
        )
    if mode == "filter":
        return torch.stack((absent, absent, absent, torch.zeros_like(absent)), dim=-1)
    raise ValueError(f"unsupported routing mode: {mode}")


def routing_weights(logits: torch.Tensor, mode: str) -> torch.Tensor:
    return _routing_log_weights(logits, mode).exp()


def routed_components(
    observation: torch.Tensor,
    mask: torch.Tensor,
    filter_means: torch.Tensor,
    filter_covariances: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    degraded = torch.tensor(
        [[False, False, False, False], [True, True, False, False],
         [False, False, True, True], [True, True, True, True]],
        device=observation.device,
    )[None] | ~mask[:, None]
    means = torch.where(degraded, filter_means, observation[:, None])
    selected = degraded.to(filter_covariances.dtype)
    reliable = 1 - selected
    covariance = (
        selected[..., :, None] * filter_covariances * selected[..., None, :]
        + reliable[..., :, None] * filter_covariances[:, :1] * reliable[..., None, :]
    )
    return means, covariance


class ComponentRoutingFilter(QualityStateFilter):
    def __init__(
        self,
        hidden_size: int = 64,
        acceleration_scale: float = 0.1,
        full_covariance: bool = True,
        routing_mode: str = "full",
        propagation_mode: str = "mixture",
    ) -> None:
        super().__init__(hidden_size, acceleration_scale, full_covariance)
        if routing_mode not in {"full", "binary", "global", "filter"}:
            raise ValueError(f"unsupported routing mode: {routing_mode}")
        if propagation_mode not in {"mixture", "joint"}:
            raise ValueError(f"unsupported propagation mode: {propagation_mode}")
        self.routing_mode = routing_mode
        self.propagation_mode = propagation_mode
        head_size = {"full": 4, "binary": 2, "global": 1, "filter": 1}[routing_mode]
        self.mode_head = nn.Linear(hidden_size + 4, head_size)

    def forward(
        self,
        observations: torch.Tensor,
        times: torch.Tensor,
        masks: torch.Tensor,
        oracle_labels: torch.Tensor | None = None,
    ) -> FilterOutput:
        observations = observations.float()
        batch, steps, dimension = observations.shape
        if dimension != 4 or times.shape != (batch, steps) or masks.shape != observations.shape:
            raise ValueError("filter inputs must have shapes [B,T,4], [B,T], and [B,T,4]")
        observed = torch.where(masks, observations, torch.zeros_like(observations))
        mean = observed[:, 0]
        identity = torch.eye(4, device=observations.device).expand(batch, -1, -1)
        covariance = identity.clone() * 100
        hidden = observations.new_zeros(batch, self.hidden_size)
        history = {name: [] for name in (
            "means", "covariances", "responsibilities", "component_means",
            "component_covariances", "mode_logits", "log_evidence",
        )}
        for step in range(steps):
            delta_t = observations.new_zeros(batch)
            residual = observations.new_zeros(batch, 2)
            increment = observations.new_zeros(batch, 2)
            if step:
                delta_t = (times[:, step] - times[:, step - 1]).to(observations.dtype).clamp_min(0)
                transition = identity.clone()
                transition[:, 0, 2] = delta_t
                transition[:, 1, 3] = delta_t
                mean = (transition @ mean[..., None]).squeeze(-1)
                covariance = (
                    transition @ covariance @ transition.transpose(-1, -2)
                    + white_acceleration_covariance(delta_t, self.acceleration_scale)
                )
                previous = observed[:, step - 1]
                residual_mask = masks[:, step, :2] & masks[:, step - 1, :2] & masks[:, step - 1, 2:]
                residual = torch.where(
                    residual_mask,
                    observed[:, step, :2] - previous[:, :2] - delta_t[:, None] * previous[:, 2:],
                    0,
                )
                increment = torch.where(
                    masks[:, step, 2:] & masks[:, step - 1, 2:],
                    observed[:, step, 2:] - previous[:, 2:],
                    0,
                )
            update = exact_quality_update(
                mean,
                covariance,
                observed[:, step],
                self.measurement_covariances(hidden),
                observations.new_zeros(batch, 4),
                masks[:, step],
            )
            features = torch.cat(
                (observed[:, step], masks[:, step].to(observations.dtype),
                 delta_t[:, None], residual, increment),
                dim=-1,
            )
            hidden = self.history_cell(features, hidden)
            head_input = torch.cat((hidden, F.log_softmax(update.log_evidence, dim=-1)), dim=-1)
            logits = _routing_log_weights(self.mode_head(head_input), self.routing_mode)
            weights = logits.exp()
            if oracle_labels is not None:
                labels = oracle_labels[:, step]
                weights = torch.where(
                    (labels >= 0)[:, None],
                    F.one_hot(labels.clamp_min(0), num_classes=4).to(weights.dtype),
                    weights,
                )
            components, component_covariance = routed_components(
                observed[:, step], masks[:, step], update.component_means, update.component_covariances
            )
            matched_mean, matched_covariance = moment_match(
                weights, components, component_covariance
            )
            if self.propagation_mode == "joint":
                mean = components[:, 3]
                covariance = component_covariance[:, 3]
            else:
                mean = matched_mean
                covariance = matched_covariance
            history["means"].append(mean)
            history["covariances"].append(matched_covariance)
            history["responsibilities"].append(weights)
            history["component_means"].append(components)
            history["component_covariances"].append(component_covariance)
            history["mode_logits"].append(logits)
            history["log_evidence"].append(update.log_evidence)
        return FilterOutput(**{name: torch.stack(values, dim=1) for name, values in history.items()})
