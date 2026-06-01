"""
TTA engine implementing MVTTASleep baselines + improved reliability-guided method.

The core `TTAEngine` exposes a `step` method that processes one batch at a time
and handles method-specific updates (NoAdapt, AdaBN, Tent, Improved MVTTASleep).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from pretrained.model.transformer.config import Config
from TTA.model_modified import RawTTA, SpectTTA
from TTA.pseudo_label import filter_mask, fuse_probs, pseudo_label_loss
from TTA.reliability import compute_reliability, EPS

logger = logging.getLogger(__name__)


@dataclass
class EngineConfig:
    num_classes: int = 5
    method: str = "improved"
    lr_raw: float = 1e-3
    lr_spect: float = 1e-3
    optimizer: str = "adam"
    weight_decay: float = 0.0
    momentum: float = 0.9
    lambda_ema: float = 0.98
    w_unc: float = 0.7
    w_tmp: float = 0.3
    temporal_window: int = 20
    temperature: float = 1.5
    tau_conf: float = 0.7
    tau_entropy: float = 0.6
    use_conf_filter: bool = True
    use_agree_filter: bool = True
    use_entropy_filter: bool = True
    use_soft_pl: bool = True
    use_uncertainty_reliability: bool = True
    use_temporal_reliability: bool = True
    use_stab_loss: bool = True
    alpha_min: float = 0.05
    alpha_max: float = 0.5
    lambda_stab: float = 0.1
    min_kept_ratio: float = 0.2
    fuse_mode: str = "product"
    fuse_exponent: float = 1.0
    reliability_eps: float = 1e-6
    reset_buffer_each_recording: bool = True


class TTABuffer:
    """
    Track per-view temporal history and the previous batch mean probability.
    """

    def __init__(self, window_size: int):
        from collections import deque

        self.window_size = window_size
        self.pred_history = deque(maxlen=window_size)
        self.prev_mean_probs: Optional[torch.Tensor] = None

    def reset(self):
        self.pred_history.clear()
        self.prev_mean_probs = None

    def update_predictions(self, preds: torch.Tensor) -> None:
        self.pred_history.extend(preds.detach().cpu().tolist())

    def get_history(self):
        return self.pred_history


@dataclass
class ViewState:
    name: str
    adapt_model: nn.Module
    retention_model: nn.Module
    optimizer: torch.optim.Optimizer
    base_lr: float
    buffer: TTABuffer
    bn_pairs: List
    alpha: float = 1.0


class TTAEngine:
    def __init__(
        self,
        raw_checkpoint: str,
        spect_checkpoint: str,
        device: torch.device,
        cfg: EngineConfig,
        window_size: int = 35,
    ):
        self.device = device
        self.cfg = cfg
        self.window_size = window_size
        self.views: Dict[str, ViewState] = {}
        self.eps = EPS
        self._build_views(raw_checkpoint, spect_checkpoint)

    def _build_views(self, raw_ckpt: str, spect_ckpt: str) -> None:
        self.views["raw"] = self._init_view(
            view_name="raw",
            checkpoint=raw_ckpt,
            base_lr=self.cfg.lr_raw,
        )
        self.views["spect"] = self._init_view(
            view_name="spect",
            checkpoint=spect_ckpt,
            base_lr=self.cfg.lr_spect,
        )

    def _init_view(self, view_name: str, checkpoint: str, base_lr: float) -> ViewState:
        adapt_model = self._load_model(view_name, checkpoint)
        retention_model = self._load_model(view_name, checkpoint)
        self._freeze_to_bn(adapt_model)
        self._freeze_to_bn(retention_model)
        adapt_model.to(self.device)
        retention_model.to(self.device)
        adapt_model.train()
        retention_model.eval()
        optimizer = self._build_optimizer(adapt_model, base_lr)
        buffer = TTABuffer(self.cfg.temporal_window)
        bn_pairs = self._collect_bn_pairs(adapt_model, retention_model)
        return ViewState(
            name=view_name,
            adapt_model=adapt_model,
            retention_model=retention_model,
            optimizer=optimizer,
            base_lr=base_lr,
            buffer=buffer,
            bn_pairs=bn_pairs,
        )

    def _load_model(self, view_name: str, checkpoint: str) -> nn.Module:
        if view_name == "raw":
            model = RawTTA(window_size=self.window_size)
            strip_prefix = "ssn."
        else:
            cfg = Config()
            cfg.epoch_seq_len = self.window_size
            model = SpectTTA(cfg)
            strip_prefix = "model."

        state_dict = torch.load(checkpoint, map_location=self.device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        cleaned = {}
        for key, value in state_dict.items():
            if key.startswith(strip_prefix):
                cleaned[key[len(strip_prefix) :]] = value
            else:
                cleaned[key] = value
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if missing:
            logger.warning("Missing keys for %s: %s", view_name, missing)
        if unexpected:
            logger.warning("Unexpected keys for %s: %s", view_name, unexpected)
        return model

    @staticmethod
    def _freeze_to_bn(model: nn.Module) -> None:
        for param in model.parameters():
            param.requires_grad = False
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                for param in module.parameters(recurse=False):
                    param.requires_grad = True
                if hasattr(module, "track_running_stats"):
                    module.track_running_stats = True
                    if getattr(module, "running_mean", None) is None:
                        module.running_mean = torch.zeros_like(module.weight.detach())
                    if getattr(module, "running_var", None) is None:
                        module.running_var = torch.ones_like(module.weight.detach())

    def _build_optimizer(self, model: nn.Module, base_lr: float) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        opt_name = self.cfg.optimizer.lower()
        if opt_name == "sgd":
            return torch.optim.SGD(
                params,
                lr=base_lr,
                momentum=self.cfg.momentum,
                weight_decay=self.cfg.weight_decay,
            )
        if opt_name == "rmsprop":
            return torch.optim.RMSprop(
                params,
                lr=base_lr,
                momentum=self.cfg.momentum,
                weight_decay=self.cfg.weight_decay,
            )
        return torch.optim.Adam(
            params,
            lr=base_lr,
            weight_decay=self.cfg.weight_decay,
        )

    @staticmethod
    def _collect_bn_pairs(adapt: nn.Module, retention: nn.Module):
        bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)
        retention_modules = dict(retention.named_modules())
        pairs = []
        for name, module in adapt.named_modules():
            if isinstance(module, bn_types) and name in retention_modules:
                pairs.append((retention_modules[name], module))
        return pairs

    @staticmethod
    def _logits_to_probs(logits: torch.Tensor, num_classes: int) -> torch.Tensor:
        logits = logits.transpose(1, 2)
        logits = logits.reshape(-1, num_classes)
        return F.softmax(logits, dim=-1)

    def reset_subject(self):
        if not self.cfg.reset_buffer_each_recording:
            return
        for view in self.views.values():
            view.buffer.reset()

    def _ema_update(self):
        momentum = self.cfg.lambda_ema
        for view in self.views.values():
            for retention_bn, adapt_bn in view.bn_pairs:
                if hasattr(retention_bn, "weight") and retention_bn.weight is not None:
                    retention_bn.weight.data.mul_(momentum).add_(adapt_bn.weight.data * (1 - momentum))
                if hasattr(retention_bn, "bias") and retention_bn.bias is not None:
                    retention_bn.bias.data.mul_(momentum).add_(adapt_bn.bias.data * (1 - momentum))
                if hasattr(retention_bn, "running_mean") and retention_bn.running_mean is not None:
                    retention_bn.running_mean.data.mul_(momentum).add_(
                        adapt_bn.running_mean.data * (1 - momentum)
                    )
                if hasattr(retention_bn, "running_var") and retention_bn.running_var is not None:
                    retention_bn.running_var.data.mul_(momentum).add_(
                        adapt_bn.running_var.data * (1 - momentum)
                    )

    def step(
        self,
        batch,
        subject_id: str,
        batch_idx: int,
        global_batch_idx: int,
    ) -> Dict:
        method = self.cfg.method.lower()
        data_dict, labels, meta = batch
        raw_x = data_dict["raw"].to(self.device)
        spect_x = data_dict["spectrogram"].to(self.device)
        labels = labels.to(self.device)
        y_true = labels.view(-1)
        inputs = {"raw": raw_x, "spect": spect_x}

        view_outputs = {}
        for name, state in self.views.items():
            track_grad = method in {"tent", "improved"}
            context = torch.enable_grad() if track_grad else torch.no_grad()
            with context:
                logits_adapt = state.adapt_model(inputs[name])
            logits_ret = state.retention_model(inputs[name])
            p_adapt = self._logits_to_probs(logits_adapt, self.cfg.num_classes)
            p_ret = self._logits_to_probs(logits_ret, self.cfg.num_classes)
            p_view = 0.5 * (p_adapt + p_ret)
            preds = torch.argmax(p_view, dim=-1)
            state.buffer.update_predictions(preds)
            reliability, rel_details = compute_reliability(p_view.detach(), state.buffer.get_history(), self.cfg)
            view_outputs[name] = {
                "p_adapt": p_adapt,
                "p_ret": p_ret,
                "p_view": p_view,
                "preds": preds,
                "reliability": reliability,
                "rel_details": rel_details,
                "prev_mean": state.buffer.prev_mean_probs,
                "mean_probs": p_view.mean(dim=0, keepdim=True),
            }
            state.buffer.prev_mean_probs = view_outputs[name]["mean_probs"].detach()
            if method == "improved":
                alpha = max(self.cfg.alpha_min, min(self.cfg.alpha_max, 1.0 - reliability))
                new_lr = state.base_lr * alpha
                for group in state.optimizer.param_groups:
                    group["lr"] = new_lr
                state.alpha = alpha
            else:
                state.alpha = 1.0

        batch_log = {
            "subject_id": subject_id,
            "batch_index": batch_idx,
            "global_batch_index": global_batch_idx,
            "method": method,
        }

        mask = None
        kept_ratio = 1.0
        kept_samples = y_true.numel()
        update_performed = False
        view_losses: Dict[str, torch.Tensor] = {}

        if method == "improved":
            p_fuse = fuse_probs(view_outputs["raw"]["p_view"].detach(), view_outputs["spect"]["p_view"].detach(), self.cfg)
            mask = filter_mask(
                p_fuse,
                view_outputs["raw"]["preds"],
                view_outputs["spect"]["preds"],
                self.cfg,
            )
            kept_samples = int(mask.sum().item())
            kept_ratio = kept_samples / float(mask.numel())
            min_kept = max(1, int(mask.numel() * self.cfg.min_kept_ratio))
            if kept_samples >= min_kept:
                for name, state in self.views.items():
                    pl_loss = pseudo_label_loss(view_outputs[name]["p_adapt"], p_fuse, mask, self.cfg)
                    if pl_loss is None:
                        continue
                    if self.cfg.use_stab_loss and view_outputs[name]["prev_mean"] is not None:
                        stability = F.mse_loss(
                            view_outputs[name]["mean_probs"],
                            view_outputs[name]["prev_mean"],
                        )
                        pl_loss = pl_loss + self.cfg.lambda_stab * stability
                    view_losses[name] = pl_loss
                if view_losses:
                    total_loss = torch.stack(list(view_losses.values())).sum()
                    for state in self.views.values():
                        state.optimizer.zero_grad()
                    total_loss.backward()
                    for name, state in self.views.items():
                        if name in view_losses:
                            state.optimizer.step()
                    self._ema_update()
                    update_performed = True
            else:
                batch_log["skip_reason"] = f"kept_ratio({kept_ratio:.2f})<min({self.cfg.min_kept_ratio:.2f})"
        elif method == "tent":
            losses = []
            for name, state in self.views.items():
                entropy = -(view_outputs[name]["p_adapt"] * view_outputs[name]["p_adapt"].clamp_min(self.eps).log()).sum(dim=-1)
                loss = entropy.mean()
                view_losses[name] = loss
                losses.append(loss)
            if losses:
                total_loss = torch.stack(losses).sum()
                for state in self.views.values():
                    state.optimizer.zero_grad()
                total_loss.backward()
                for state in self.views.values():
                    state.optimizer.step()
                self._ema_update()
                update_performed = True
        elif method == "adabn":
            # Running stats already updated during the forward pass when the models were in train() mode.
            update_performed = False
        else:  # noadapt
            update_performed = False

        rel_raw = view_outputs["raw"]["reliability"]
        rel_spect = view_outputs["spect"]["reliability"]
        weight_sum = rel_raw + rel_spect + self.cfg.reliability_eps
        w_raw = rel_raw / weight_sum
        w_spect = rel_spect / weight_sum
        p_final = w_raw * view_outputs["raw"]["p_view"] + w_spect * view_outputs["spect"]["p_view"]
        preds = torch.argmax(p_final, dim=-1)
        acc = (preds == y_true).float().mean().item()

        batch_log.update(
            {
                "reliability_raw": rel_raw,
                "reliability_tf": rel_spect,
                "entropy_raw": view_outputs["raw"]["rel_details"]["entropy_norm"],
                "entropy_tf": view_outputs["spect"]["rel_details"]["entropy_norm"],
                "alpha_raw": self.views["raw"].alpha,
                "alpha_tf": self.views["spect"].alpha,
                "kept_ratio": kept_ratio,
                "kept_samples": kept_samples,
                "update_performed": int(update_performed),
                "batch_acc": acc,
            }
        )

        return {
            "predictions": preds.detach().cpu(),
            "targets": y_true.detach().cpu(),
            "meta": meta,
            "batch_log": batch_log,
        }


__all__ = [
    "EngineConfig",
    "TTAEngine",
    "TTABuffer",
]
