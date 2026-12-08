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
    ranked_scores = scores[order]
    positives = torch.cumsum(ranked, dim=0)
    precision = positives / torch.arange(
        1, ranked.numel() + 1, device=scores.device, dtype=scores.dtype
    )
    thresholds = torch.cat(
        (ranked_scores[:-1] != ranked_scores[1:], torch.ones(1, device=scores.device, dtype=torch.bool))
    )
    positives = positives[thresholds]
    previous = torch.cat((positives.new_zeros(1), positives[:-1]))
    return (precision[thresholds] * (positives - previous)).sum() / positives[-1]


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
    if responsibilities.ndim != 2 or responsibilities.shape[-1] != 4:
        raise ValueError("responsibilities must have shape [B,4]")
    if labels.ndim != 1 or labels.shape[0] != responsibilities.shape[0]:
        raise ValueError("labels must have shape [B] aligned with responsibilities")
    valid_labels = (labels == -1) | (labels == 0) | (labels == 1) | (labels == 2) | (labels == 3)
    if not valid_labels.all():
        raise ValueError("quality labels must be -1 or one of 0, 1, 2, 3")
    labeled = labels >= 0
    responsibilities = responsibilities[labeled]
    labels = labels[labeled]
    if not labels.numel():
        return {name: float("nan") for name in (
            "position_auroc", "position_auprc", "velocity_auroc", "velocity_auprc",
            "macro_f1", "balanced_accuracy", "position_brier", "velocity_brier", "ece",
        )}
    probabilities = responsibilities.sum(dim=-1)
    if (
        not torch.isfinite(responsibilities).all()
        or torch.any(responsibilities < 0)
        or not torch.allclose(probabilities, torch.ones_like(probabilities))
    ):
        raise ValueError("responsibilities must contain finite, nonnegative probabilities summing to one")
    position_labels = (labels == 1) | (labels == 3)
    velocity_labels = (labels == 2) | (labels == 3)
    position_scores = responsibilities[:, 1] + responsibilities[:, 3]
    velocity_scores = responsibilities[:, 2] + responsibilities[:, 3]
    predictions = responsibilities.argmax(dim=-1)
    classes = torch.arange(4, device=labels.device)
    true_count = (labels[:, None] == classes).sum(dim=0)
    predicted_count = (predictions[:, None] == classes).sum(dim=0)
    true_positive = ((labels[:, None] == classes) & (predictions[:, None] == classes)).sum(dim=0)
    denominator = true_count + predicted_count
    f1 = torch.where(
        denominator > 0,
        2 * true_positive.to(responsibilities.dtype) / denominator,
        torch.zeros_like(denominator, dtype=responsibilities.dtype),
    )
    recall = true_positive[true_count > 0].to(responsibilities.dtype) / true_count[true_count > 0]
    confidence, _ = responsibilities.max(dim=-1)
    bins = (confidence * 10).long().clamp_max(9)
    ece = responsibilities.new_zeros(())
    for index in range(10):
        in_bin = bins == index
        if in_bin.any():
            accuracy = (predictions[in_bin] == labels[in_bin]).to(responsibilities.dtype).mean()
            ece += in_bin.to(responsibilities.dtype).mean() * (accuracy - confidence[in_bin].mean()).abs()

    def metric_or_nan(metric, scores, targets):
        return metric(scores, targets) if targets.any() and not targets.all() else scores.new_tensor(float("nan"))

    return {
        "position_auroc": float(metric_or_nan(binary_auroc, position_scores, position_labels)),
        "position_auprc": float(metric_or_nan(binary_auprc, position_scores, position_labels)),
        "velocity_auroc": float(metric_or_nan(binary_auroc, velocity_scores, velocity_labels)),
        "velocity_auprc": float(metric_or_nan(binary_auprc, velocity_scores, velocity_labels)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "position_brier": float((position_scores - position_labels.to(position_scores)).square().mean()),
        "velocity_brier": float((velocity_scores - velocity_labels.to(velocity_scores)).square().mean()),
        "ece": float(ece),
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
