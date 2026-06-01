"""
Reliability utilities for MVTTASleep test-time adaptation.

This module factors out the entropy and temporal stability calculations that
the improved method relies on. Keeping the logic isolated makes it easy to run
ablations (e.g., disabling temporal reliability) without touching the rest of
the adaptation pipeline.
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple, Dict

import torch

EPS = 1e-6


def compute_entropy(probs: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """
    Compute the entropy for a batch of probability distributions.

    Args:
        probs: Tensor with shape (N, C) containing probabilities that sum to 1.
        eps: Small constant for numerical stability.

    Returns:
        Tensor of shape (N,) containing entropy values.
    """
    probs = probs.clamp_min(eps)
    return -(probs * probs.log()).sum(dim=-1)


def temporal_switch_rate(pred_history: Iterable[int], window_size: int) -> float:
    """
    Compute the normalized switch rate of the most recent predictions.

    Args:
        pred_history: Iterable of historical argmax predictions.
        window_size: Number of recent epochs to consider.

    Returns:
        Switch rate in [0, 1]. Zero indicates perfectly stable predictions.
    """
    history = list(pred_history)[-window_size:] if window_size > 0 else list(pred_history)
    if len(history) < 2:
        return 0.0
    switches = sum(1 for i in range(1, len(history)) if history[i] != history[i - 1])
    return switches / float(len(history) - 1)


def compute_reliability(
    probs: torch.Tensor,
    pred_history: Iterable[int],
    cfg,
) -> Tuple[float, Dict[str, float]]:
    """
    Combine uncertainty- and temporal-based reliability scores.

    Args:
        probs: View-level probabilities (N, C).
        pred_history: Iterator of previous predictions for temporal stability.
        cfg: Namespace/dataclass with attributes:
            - num_classes
            - w_unc / w_tmp
            - use_uncertainty_reliability / use_temporal_reliability
            - temporal_window

    Returns:
        Tuple (reliability, details) where reliability is a scalar in [0, 1].
    """
    entropy = compute_entropy(probs)
    log_c = math.log(getattr(cfg, "num_classes", probs.size(-1)) + EPS)
    normalized_entropy = entropy / log_c
    r_unc_tensor = 1.0 - normalized_entropy
    r_unc = float(r_unc_tensor.mean().item())

    switch_rate = temporal_switch_rate(pred_history, getattr(cfg, "temporal_window", 20))
    r_tmp = 1.0 - switch_rate

    reliability = 0.0
    if getattr(cfg, "use_uncertainty_reliability", True):
        reliability += getattr(cfg, "w_unc", 0.7) * r_unc
    if getattr(cfg, "use_temporal_reliability", True):
        reliability += getattr(cfg, "w_tmp", 0.3) * r_tmp
    if not getattr(cfg, "use_uncertainty_reliability", True) and not getattr(cfg, "use_temporal_reliability", True):
        reliability = 0.5  # Neutral default when all components are disabled.

    reliability = float(min(1.0, max(0.0, reliability)))
    details = {
        "entropy_norm": float(normalized_entropy.mean().item()),
        "r_unc": r_unc,
        "r_tmp": r_tmp,
        "switch_rate": switch_rate,
    }
    return reliability, details


__all__ = [
    "compute_entropy",
    "temporal_switch_rate",
    "compute_reliability",
]
