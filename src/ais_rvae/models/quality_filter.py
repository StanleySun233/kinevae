from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ais_rvae.contracts import FilterOutput
from ais_rvae.models.process import white_acceleration_covariance


@dataclass(frozen=True)
class QualityUpdate:
    responsibilities: torch.Tensor
    component_means: torch.Tensor
    component_covariances: torch.Tensor
    matched_mean: torch.Tensor
    matched_covariance: torch.Tensor
    log_evidence: torch.Tensor


def moment_match(
    weights: torch.Tensor,
    means: torch.Tensor,
    covariances: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    matched_mean = torch.sum(weights[..., None] * means, dim=1)
    centered = means - matched_mean[:, None]
    matched_covariance = torch.sum(
        weights[..., None, None]
        * (covariances + centered[..., :, None] * centered[..., None, :]),
        dim=1,
    )
    return matched_mean, matched_covariance


def _stable_cholesky(matrix: torch.Tensor) -> torch.Tensor:
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    for jitter in (0.0, 1e-6, 1e-5, 1e-4):
        factor, info = torch.linalg.cholesky_ex(matrix + jitter * identity)
        if not torch.any(info):
            return factor
    minimum = torch.nan_to_num(matrix, nan=0.0).amin().item()
    maximum = torch.nan_to_num(matrix, nan=0.0).amax().item()
    finite = torch.isfinite(matrix).all().item()
    eigenvalue = torch.linalg.eigvalsh(torch.nan_to_num(matrix)).amin().item()
    raise RuntimeError(
        f"Cholesky failed: finite={finite}, min={minimum}, max={maximum}, min_eigenvalue={eigenvalue}"
    )


def _mask_codes(mask: torch.Tensor) -> torch.Tensor:
    powers = 2 ** torch.arange(mask.shape[-1], device=mask.device, dtype=torch.int64)
    return torch.sum(mask.to(torch.int64) * powers, dim=-1)


def exact_quality_update(
    prior_mean: torch.Tensor,
    prior_covariance: torch.Tensor,
    observation: torch.Tensor,
    mode_covariance: torch.Tensor,
    mode_logits: torch.Tensor,
    observation_mask: torch.Tensor | None = None,
    oracle_labels: torch.Tensor | None = None,
) -> QualityUpdate:
    prior_mean = prior_mean.float()
    prior_covariance = prior_covariance.float()
    observation = observation.float()
    mode_covariance = mode_covariance.float()
    mode_logits = mode_logits.float()
    batch, dimension = prior_mean.shape
    modes = mode_logits.shape[-1]
    if observation_mask is None:
        observation_mask = torch.ones_like(observation, dtype=torch.bool)
    component_means = prior_mean[:, None].expand(-1, modes, -1).clone()
    component_covariances = prior_covariance[:, None].expand(-1, modes, -1, -1).clone()
    log_evidence = torch.zeros(batch, modes, device=prior_mean.device, dtype=prior_mean.dtype)
    codes = _mask_codes(observation_mask)
    for code in torch.unique(codes).tolist():
        rows = torch.where(codes == code)[0]
        observed = torch.where(observation_mask[rows[0]])[0]
        if not observed.numel():
            continue
        mean = prior_mean.index_select(0, rows)
        covariance = prior_covariance.index_select(0, rows)
        measured = observation.index_select(0, rows).index_select(1, observed)
        observed_mean = mean.index_select(1, observed)
        observed_covariance = covariance.index_select(1, observed).index_select(2, observed)
        noise = mode_covariance.index_select(0, rows).index_select(2, observed).index_select(3, observed)
        innovation_covariance = observed_covariance[:, None] + noise
        cholesky = _stable_cholesky(innovation_covariance)
        residual = measured - observed_mean
        solved = torch.cholesky_solve(residual[:, None, :, None], cholesky).squeeze(-1)
        log_determinant = 2 * torch.log(torch.diagonal(cholesky, dim1=-2, dim2=-1)).sum(-1)
        evidence = -0.5 * (
            observed.numel() * math.log(2 * math.pi)
            + log_determinant
            + torch.sum(residual[:, None] * solved, dim=-1)
        )
        cross = covariance.index_select(2, observed)
        right_hand_side = cross[:, None].transpose(-1, -2).expand(-1, modes, -1, -1)
        gain = torch.cholesky_solve(right_hand_side, cholesky).transpose(-1, -2)
        updated_mean = mean[:, None] + torch.matmul(gain, residual[:, None, :, None]).squeeze(-1)
        transform = torch.eye(
            dimension, device=mean.device, dtype=mean.dtype
        ).expand(rows.numel(), modes, -1, -1).clone()
        transform[:, :, :, observed] -= gain
        updated_covariance = (
            transform
            @ covariance[:, None]
            @ transform.transpose(-1, -2)
            + gain @ noise @ gain.transpose(-1, -2)
        )
        updated_covariance = 0.5 * (updated_covariance + updated_covariance.transpose(-1, -2))
        component_means[rows] = updated_mean
        component_covariances[rows] = updated_covariance
        log_evidence[rows] = evidence
    responsibilities = torch.softmax(mode_logits + log_evidence, dim=-1)
    if oracle_labels is not None:
        oracle_rows = torch.where(oracle_labels >= 0)[0]
        if oracle_rows.numel():
            responsibilities = responsibilities.clone()
            responsibilities[oracle_rows] = F.one_hot(
                oracle_labels[oracle_rows], num_classes=modes
            ).to(responsibilities.dtype)
    matched_mean, matched_covariance = moment_match(
        responsibilities, component_means, component_covariances
    )
    return QualityUpdate(
        responsibilities,
        component_means,
        component_covariances,
        matched_mean,
        matched_covariance,
        log_evidence,
    )


def _lower_triangular(raw: torch.Tensor, dimension: int) -> torch.Tensor:
    output = raw.new_zeros(raw.shape[0], dimension, dimension)
    row, column = torch.tril_indices(dimension, dimension, device=raw.device)
    values = raw.clone()
    diagonal = row == column
    values[:, diagonal] = F.softplus(values[:, diagonal])
    output[:, row, column] = values
    return output


class QualityStateFilter(nn.Module):
    def __init__(
        self,
        hidden_size: int = 64,
        acceleration_scale: float = 0.1,
        full_covariance: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.full_covariance = full_covariance
        self.register_buffer("acceleration_scale", torch.tensor(float(acceleration_scale)))
        self.mode_head = nn.Linear(hidden_size, 4)
        self.covariance_head = nn.Linear(hidden_size, 26)
        self.history_cell = nn.GRUCell(13, hidden_size)

    def measurement_covariances(self, hidden: torch.Tensor) -> torch.Tensor:
        raw = self.covariance_head(hidden.float())
        base_factor = _lower_triangular(raw[:, :10], 4)
        identity = torch.eye(4, device=raw.device, dtype=raw.dtype)
        base = base_factor @ base_factor.transpose(-1, -2) + 1e-3 * identity
        position_factor = _lower_triangular(raw[:, 10:13], 2)
        velocity_factor = _lower_triangular(raw[:, 13:16], 2)
        joint_factor = _lower_triangular(raw[:, 16:26], 4)
        position_increment = base.new_zeros(base.shape)
        velocity_increment = base.new_zeros(base.shape)
        position_increment[:, :2, :2] = position_factor @ position_factor.transpose(-1, -2)
        velocity_increment[:, 2:, 2:] = velocity_factor @ velocity_factor.transpose(-1, -2)
        joint_increment = joint_factor @ joint_factor.transpose(-1, -2)
        covariance = torch.stack(
            (
                base,
                base + position_increment,
                base + velocity_increment,
                base + joint_increment,
            ),
            dim=1,
        )
        if not self.full_covariance:
            covariance = torch.diag_embed(torch.diagonal(covariance, dim1=-2, dim2=-1))
        return covariance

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
        mean = torch.where(masks[:, 0], observations[:, 0], torch.zeros_like(observations[:, 0]))
        covariance = torch.eye(4, device=observations.device).expand(batch, -1, -1).clone() * 100
        hidden = observations.new_zeros(batch, self.hidden_size)
        means = []
        covariances = []
        responsibilities = []
        component_means = []
        component_covariances = []
        mode_logits_history = []
        log_evidence = []
        identity = torch.eye(4, device=observations.device).expand(batch, -1, -1)
        for step in range(steps):
            delta_t = torch.zeros(batch, device=observations.device, dtype=observations.dtype)
            if step:
                delta_t = (times[:, step] - times[:, step - 1]).to(observations.dtype).clamp_min(0)
                transition = identity.clone()
                transition[:, 0, 2] = delta_t
                transition[:, 1, 3] = delta_t
                mean = torch.matmul(transition, mean[..., None]).squeeze(-1)
                process = white_acceleration_covariance(delta_t, self.acceleration_scale)
                covariance = transition @ covariance @ transition.transpose(-1, -2) + process
            mode_logits = self.mode_head(hidden.float())
            measurement_covariance = self.measurement_covariances(hidden)
            labels = oracle_labels[:, step] if oracle_labels is not None else None
            update = exact_quality_update(
                mean,
                covariance,
                observations[:, step],
                measurement_covariance,
                mode_logits,
                masks[:, step],
                labels,
            )
            mean = update.matched_mean
            covariance = update.matched_covariance
            cell_input = torch.cat(
                (
                    mean,
                    torch.diagonal(covariance, dim1=-2, dim2=-1),
                    masks[:, step].to(mean.dtype),
                    delta_t[:, None],
                ),
                dim=-1,
            )
            hidden = self.history_cell(cell_input, hidden)
            means.append(mean)
            covariances.append(covariance)
            responsibilities.append(update.responsibilities)
            component_means.append(update.component_means)
            component_covariances.append(update.component_covariances)
            mode_logits_history.append(mode_logits)
            log_evidence.append(update.log_evidence)
        return FilterOutput(
            means=torch.stack(means, dim=1),
            covariances=torch.stack(covariances, dim=1),
            responsibilities=torch.stack(responsibilities, dim=1),
            component_means=torch.stack(component_means, dim=1),
            component_covariances=torch.stack(component_covariances, dim=1),
            mode_logits=torch.stack(mode_logits_history, dim=1),
            log_evidence=torch.stack(log_evidence, dim=1),
        )
