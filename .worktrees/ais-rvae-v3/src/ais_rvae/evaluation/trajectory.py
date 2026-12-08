from __future__ import annotations

import torch


def ade(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape or mask.shape != target.shape[:2]:
        raise ValueError("trajectory tensors must align as [B,H,2], [B,H,2], and [B,H]")
    distance = torch.linalg.vector_norm(prediction - target, dim=-1)
    return distance[mask].mean()


def fde(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not mask.any(dim=1).all():
        raise ValueError("every trajectory must contain at least one valid target")
    horizon = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, horizon[None], -1).max(dim=1).values
    rows = torch.arange(mask.shape[0], device=mask.device)
    return torch.linalg.vector_norm(prediction[rows, last] - target[rows, last], dim=-1).mean()
