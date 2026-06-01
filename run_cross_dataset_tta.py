"""
Cross-dataset MVTTASleep test-time adaptation script.

This script wires together the new reliability + pseudo-label modules, supports
baselines (NoAdapt/AdaBN/Tent), and produces reproducible metrics/curves.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch

from TTA.dataset_adapter import DatasetAdapter
from TTA.metrics import MetricBundle, compute_metrics, save_csv, save_json
from TTA.tta_engine import EngineConfig, TTAEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-dataset MVTTASleep + Online TTA runner.")
    parser.add_argument("--train_dataset", type=str, default="SleepEDF")
    parser.add_argument("--test_dataset", type=str, default="SHHS")
    parser.add_argument("--test_data_dir", type=str, default="data/shhs/npzs")
    parser.add_argument("--raw_checkpoint", type=str, default="pretrained_model/raw_shhs_329.pth")
    parser.add_argument("--spect_checkpoint", type=str, default="pretrained_model/spect_shhs_329.pth")
    parser.add_argument("--exp_name", type=str, default="mvttasleep_improved")
    parser.add_argument("--output_dir", type=str, default="result/tta_experiments")
    parser.add_argument("--method", type=str, default="improved", choices=["noadapt", "adabn", "tent", "improved"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--window_size", type=int, default=35)
    parser.add_argument("--subject_limit", type=int, default=None, help="Optional subject limit for quick debugging.")
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--lr_raw", type=float, default=1e-3)
    parser.add_argument("--lr_spect", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd", "rmsprop"])
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lambda_ema", type=float, default=0.98)
    parser.add_argument("--w_unc", type=float, default=0.7)
    parser.add_argument("--w_tmp", type=float, default=0.3)
    parser.add_argument("--temporal_window", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=1.5, help="Pseudo-label temperature.")
    parser.add_argument("--tau_conf", type=float, default=0.7)
    parser.add_argument("--tau_entropy", type=float, default=0.6)
    parser.add_argument("--alpha_min", type=float, default=0.05)
    parser.add_argument("--alpha_max", type=float, default=0.5)
    parser.add_argument("--lambda_stab", type=float, default=0.1)
    parser.add_argument("--min_kept_ratio", type=float, default=0.2)
    parser.add_argument("--fuse_mode", type=str, default="product", choices=["product", "gmean", "average"])
    parser.add_argument("--fuse_exponent", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable_uncertainty_reliability", action="store_true")
    parser.add_argument("--disable_temporal_reliability", action="store_true")
    parser.add_argument("--disable_conf_filter", action="store_true")
    parser.add_argument("--disable_agree_filter", action="store_true")
    parser.add_argument("--disable_entropy_filter", action="store_true")
    parser.add_argument("--hard_pseudo_labels", action="store_true", help="Switch to hard CE pseudo-labels.")
    parser.add_argument("--disable_stab_loss", action="store_true")
    parser.add_argument("--no_reset_buffer", action="store_true")
    return parser.parse_args()


def set_seed(seed: int, device: str = "cuda"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.lower() != "cpu" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_engine_config(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        num_classes=args.num_classes,
        method=args.method,
        lr_raw=args.lr_raw,
        lr_spect=args.lr_spect,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        lambda_ema=args.lambda_ema,
        w_unc=args.w_unc,
        w_tmp=args.w_tmp,
        temporal_window=args.temporal_window,
        temperature=args.temperature,
        tau_conf=args.tau_conf,
        tau_entropy=args.tau_entropy,
        use_conf_filter=not args.disable_conf_filter,
        use_agree_filter=not args.disable_agree_filter,
        use_entropy_filter=not args.disable_entropy_filter,
        use_soft_pl=not args.hard_pseudo_labels,
        use_uncertainty_reliability=not args.disable_uncertainty_reliability,
        use_temporal_reliability=not args.disable_temporal_reliability,
        use_stab_loss=not args.disable_stab_loss,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        lambda_stab=args.lambda_stab,
        min_kept_ratio=args.min_kept_ratio,
        fuse_mode=args.fuse_mode,
        fuse_exponent=args.fuse_exponent,
        reset_buffer_each_recording=not args.no_reset_buffer,
    )


def summarize_metrics(
    predictions: Dict[str, List[int]],
    targets: Dict[str, List[int]],
    num_classes: int,
) -> Dict[str, MetricBundle]:
    summary = {}
    for subject_id in sorted(predictions.keys()):
        summary[subject_id] = compute_metrics(targets[subject_id], predictions[subject_id], num_classes)
    return summary


def save_metrics(exp_dir: str, overall: MetricBundle, per_subject: Dict[str, MetricBundle]):
    overall_json = {
        "overall": overall.to_dict(),
        "per_subject": {sid: bundle.to_dict() for sid, bundle in per_subject.items()},
    }
    save_json(os.path.join(exp_dir, "metrics.json"), overall_json)

    overall_row = {"split": "overall"}
    overall_row.update(overall.to_dict())
    save_csv(
        os.path.join(exp_dir, "metrics_overall.csv"),
        rows=[overall_row],
        headers=list(overall_row.keys()),
    )

    if per_subject:
        rows = []
        for sid, bundle in per_subject.items():
            row = {"subject_id": sid}
            row.update(bundle.to_dict())
            rows.append(row)
        headers = list(rows[0].keys())
        save_csv(os.path.join(exp_dir, "metrics_per_subject.csv"), rows=rows, headers=headers)


def save_batch_logs(exp_dir: str, batch_logs: List[Dict]):
    if not batch_logs:
        return
    headers = sorted(batch_logs[0].keys())
    save_csv(os.path.join(exp_dir, "adaptation_curve.csv"), batch_logs, headers=headers)
    np.save(os.path.join(exp_dir, "adaptation_curve.npy"), batch_logs, allow_pickle=True)


def main():
    args = parse_args()
    set_seed(args.seed, args.device)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    os.makedirs(args.output_dir, exist_ok=True)
    exp_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    adapter = DatasetAdapter(
        dataset_name=args.test_dataset,
        data_dir=args.test_data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        window_size=args.window_size,
    )
    subject_loaders = adapter.build(limit=args.subject_limit)
    if not subject_loaders:
        raise RuntimeError("No subject loaders were created. Check --test_data_dir.")

    cfg = prepare_engine_config(args)
    engine = TTAEngine(
        raw_checkpoint=args.raw_checkpoint,
        spect_checkpoint=args.spect_checkpoint,
        device=device,
        cfg=cfg,
        window_size=args.window_size,
    )

    subject_predictions = defaultdict(list)
    subject_targets = defaultdict(list)
    overall_preds, overall_targets = [], []
    batch_logs: List[Dict] = []

    global_batch_idx = 0
    for subject_entry in subject_loaders:
        engine.reset_subject()
        for local_batch_idx, batch in enumerate(subject_entry.loader):
            result = engine.step(batch, subject_entry.subject_id, local_batch_idx, global_batch_idx)
            preds = result["predictions"].tolist()
            trues = result["targets"].tolist()
            meta = result["meta"]
            for idx, sid in enumerate(meta["epoch_subject_ids"]):
                subject_predictions[sid].append(preds[idx])
                subject_targets[sid].append(trues[idx])
            overall_preds.extend(preds)
            overall_targets.extend(trues)
            batch_logs.append(result["batch_log"])
            global_batch_idx += 1

    overall_metrics = compute_metrics(overall_targets, overall_preds, args.num_classes)
    per_subject_metrics = summarize_metrics(subject_predictions, subject_targets, args.num_classes)
    save_metrics(exp_dir, overall_metrics, per_subject_metrics)
    save_batch_logs(exp_dir, batch_logs)

    config_snapshot = vars(args)
    config_snapshot["device"] = str(device)
    with open(os.path.join(exp_dir, "run_config.json"), "w", encoding="utf-8") as fp:
        json.dump(config_snapshot, fp, indent=2, ensure_ascii=False)

    print(f"Experiment directory: {exp_dir}")
    print(f"Overall accuracy: {overall_metrics.accuracy:.4f}")
    print(f"Overall macro-F1: {overall_metrics.macro_f1:.4f}")
    print(f"Overall kappa: {overall_metrics.kappa:.4f}")


if __name__ == "__main__":
    main()
