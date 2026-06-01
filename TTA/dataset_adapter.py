"""
Dataset adapter that unifies SleepEDF/SHHS style loaders for cross-dataset TTA.

If you plug in a different dataset structure, replace the `_resolve_loader`
method and/or plug your custom PyTorch Dataset in the `SubjectDatasetWrapper`.
All downstream scripts expect batches to follow this adapter's output format:
    data_dict = {"raw": Tensor[B, 1, W, 3000], "spectrogram": Tensor[B, W, 29, 128]}
    labels = Tensor[B, W]
    meta = {"epoch_subject_ids": List[str], "epoch_indices": List[int]}
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from utils.DataGen_edf import get_all_data as get_all_data_sleepedf
from utils.DataGen_shhs import get_all_data as get_all_data_shhs


@dataclass
class SubjectDataLoader:
    subject_id: str
    loader: DataLoader
    num_windows: int
    num_epochs: int


class SubjectDatasetWrapper(Dataset):
    """
    Wrap the provided SleepData dataset to attach subject metadata.
    """

    def __init__(self, dataset: Dataset, subject_id: str, window_size: int):
        self.dataset = dataset
        self.subject_id = subject_id
        self.window_size = window_size

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index):
        data, label = self.dataset[index]
        meta = {
            "subject_id": self.subject_id,
            "window_index": index,
            "start_epoch": index * self.window_size,
            "window_size": self.window_size,
        }
        return data, label, meta


def subject_collate_fn(batch):
    """
    Collate function that merges the metadata into flat lists of per-epoch IDs.
    """
    raw_list, spect_list, label_list = [], [], []
    subject_ids, epoch_indices = [], []
    for data, label, meta in batch:
        raw_list.append(data["raw"])
        spect_list.append(data["spectrogram"])
        label_list.append(label)

        stride = label.shape[-1]
        start_epoch = meta["start_epoch"]
        subject_ids.extend([meta["subject_id"]] * stride)
        epoch_indices.extend([start_epoch + i for i in range(stride)])

    raw = torch.stack(raw_list, dim=0)
    spectrogram = torch.stack(spect_list, dim=0)
    labels = torch.stack(label_list, dim=0)
    meta = {
        "epoch_subject_ids": subject_ids,
        "epoch_indices": epoch_indices,
    }
    return {"raw": raw, "spectrogram": spectrogram}, labels, meta


class DatasetAdapter:
    """
    Helper that discovers .npz files for the requested dataset and emits
    per-subject PyTorch dataloaders.
    """

    def __init__(
        self,
        dataset_name: str,
        data_dir: str,
        batch_size: int,
        num_workers: int,
        window_size: int = 35,
        stride: Optional[int] = None,
        two_d: bool = True,
    ):
        self.dataset_name = dataset_name.lower()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.window_size = window_size
        self.stride = stride or window_size
        self.two_d = two_d

    def _resolve_loader(self) -> Callable:
        if self.dataset_name == "sleepedf":
            return get_all_data_sleepedf
        if self.dataset_name == "shhs":
            return get_all_data_shhs
        raise ValueError(
            f"Unknown dataset '{self.dataset_name}'. Please plug your loader "
            "into TTA/dataset_adapter.py::_resolve_loader."
        )

    def _gather_npz_files(self) -> List[str]:
        files = [
            os.path.join(self.data_dir, f)
            for f in os.listdir(self.data_dir)
            if f.endswith(".npz")
        ]
        files.sort()
        if not files:
            raise FileNotFoundError(f"No .npz files found under {self.data_dir}")
        return files

    def build(self, limit: Optional[int] = None) -> List[SubjectDataLoader]:
        loader_fn = self._resolve_loader()
        npz_files = self._gather_npz_files()
        if limit is not None:
            npz_files = npz_files[:limit]
        datasets = loader_fn(npz_files)
        subject_dataloaders: List[SubjectDataLoader] = []

        for idx, dataset in enumerate(datasets):
            dataset.normalization()
            subject_id = f"{self.dataset_name}_subject_{idx:03d}"
            wrapped_dataset = SubjectDatasetWrapper(dataset, subject_id, self.window_size)
            loader = DataLoader(
                wrapped_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                drop_last=False,
                collate_fn=subject_collate_fn,
            )
            num_windows = len(wrapped_dataset)
            subject_dataloaders.append(
                SubjectDataLoader(
                    subject_id=subject_id,
                    loader=loader,
                    num_windows=num_windows,
                    num_epochs=num_windows * self.window_size,
                )
            )
        return subject_dataloaders


__all__ = ["DatasetAdapter", "SubjectDataLoader", "subject_collate_fn"]
