"""
Metrics helpers for cross-dataset MVTTASleep evaluations.

The functions here consolidate how we compute/serialize the requested
statistics so that training/ablation scripts can stay focused on modeling.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score


@dataclass
class MetricBundle:
    accuracy: float
    macro_f1: float
    kappa: float
    per_class_recall: List[float]
    support: int

    def to_dict(self, prefix: str = "") -> Dict[str, float]:
        data = {
            f"{prefix}accuracy": self.accuracy,
            f"{prefix}macro_f1": self.macro_f1,
            f"{prefix}kappa": self.kappa,
            f"{prefix}support": self.support,
        }
        for cls_idx, recall in enumerate(self.per_class_recall):
            data[f"{prefix}recall_c{cls_idx}"] = recall
        return data


def compute_metrics(y_true: List[int], y_pred: List[int], num_classes: int) -> MetricBundle:
    arr_true = np.asarray(y_true)
    arr_pred = np.asarray(y_pred)
    per_class = recall_score(
        arr_true,
        arr_pred,
        labels=list(range(num_classes)),
        average=None,
        zero_division=0,
    )
    bundle = MetricBundle(
        accuracy=accuracy_score(arr_true, arr_pred),
        macro_f1=f1_score(arr_true, arr_pred, average="macro", zero_division=0),
        kappa=cohen_kappa_score(arr_true, arr_pred),
        per_class_recall=per_class.tolist(),
        support=len(arr_true),
    )
    return bundle


def save_json(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)


def save_csv(path: str, rows: List[Dict[str, float]], headers: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


__all__ = [
    "MetricBundle",
    "compute_metrics",
    "save_json",
    "save_csv",
]
