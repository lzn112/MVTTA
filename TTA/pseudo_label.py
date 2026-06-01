"""
Pseudo-label utilities for MVTTASleep test-time adaptation.

This module handles probability fusion, filtering, and pseudo-label loss
computation so that the adaptation engine can remain concise.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from TTA.reliability import compute_entropy, EPS


def fuse_probs(p_raw: torch.Tensor, p_tf: torch.Tensor, cfg) -> torch.Tensor:
    """
    Fuse the two-view probabilities using the selected strategy.

    Args:
        p_raw: Probabilities from the raw view (N, C).
        p_tf: Probabilities from the TF view (N, C).
        cfg: Namespace/dataclass providing:
            - fuse_mode ("product", "gmean", "average")
            - fuse_exponent
            - temperature

    Returns:
        Temperature-scaled fused probability distribution.
    """
    mode = getattr(cfg, "fuse_mode", "product").lower()
    exponent = getattr(cfg, "fuse_exponent", 1.0)
    eps = EPS

    p_raw = p_raw.clamp_min(eps)
    p_tf = p_tf.clamp_min(eps)

    if mode == "average":
        fused = 0.5 * (p_raw.pow(exponent) + p_tf.pow(exponent))
    elif mode == "gmean":
        fused = torch.sqrt(p_raw.pow(exponent) * p_tf.pow(exponent))
    else:  # default to multiplicative fusion
        fused = p_raw.pow(exponent) * p_tf.pow(exponent)

    fused = fused / fused.sum(dim=-1, keepdim=True).clamp_min(eps)
    logits = torch.log(fused.clamp_min(eps)) / getattr(cfg, "temperature", 1.0)
    return torch.softmax(logits, dim=-1)


def filter_mask(
    p_fuse: torch.Tensor,
    y_raw: torch.Tensor,
    y_tf: torch.Tensor,
    cfg,
) -> torch.Tensor:
    """
    Generate a boolean mask indicating which samples pass the filtering rules.
    """
    mask = torch.ones_like(y_raw, dtype=torch.bool)
    if getattr(cfg, "use_conf_filter", True):
        confidence = p_fuse.max(dim=-1)[0]
        mask &= confidence >= getattr(cfg, "tau_conf", 0.7)
    if getattr(cfg, "use_agree_filter", True):
        mask &= y_raw == y_tf
    if getattr(cfg, "use_entropy_filter", True):
        log_c = torch.log(torch.tensor(getattr(cfg, "num_classes", p_fuse.size(-1)), device=p_fuse.device, dtype=p_fuse.dtype) + EPS)
        entropy_norm = compute_entropy(p_fuse) / log_c
        mask &= entropy_norm <= getattr(cfg, "tau_entropy", 0.6)
    return mask


def pseudo_label_loss(
    pred_probs: torch.Tensor,
    target_probs: torch.Tensor,
    mask: torch.Tensor,
    cfg,
) -> torch.Tensor | None:
    """
    Compute the pseudo-label loss (soft KL or hard CE) using the mask.
    """
    eps = EPS
    if mask is not None:
        pred_probs = pred_probs[mask]
        target_probs = target_probs[mask]
    if pred_probs.numel() == 0:
        return None
    pred_probs = pred_probs.clamp_min(eps)
    target_probs = target_probs.clamp_min(eps)
    if getattr(cfg, "use_soft_pl", True):
        loss = torch.sum(target_probs * (target_probs.log() - pred_probs.log()), dim=-1).mean()
    else:
        hard_labels = target_probs.argmax(dim=-1)
        loss = F.nll_loss(pred_probs.log(), hard_labels)
    return loss


__all__ = [
    "fuse_probs",
    "filter_mask",
    "pseudo_label_loss",
]
