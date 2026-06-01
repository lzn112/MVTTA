import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import List
import numpy as np
import torch

from utils.data import SleepData
from utils.file_loader_shhs import load_npz_files_SHHS
from typing import Tuple,List

data_type_mapping = {
    1: "raw",
    2: "spectrogram",
    3: "all"
}


def _get_datasets(
        npz_files: List[str],
        datatype: int = 3,
        stride: int = 35,
        two_d: bool = True,
) -> List[SleepData]:
    datasets = []

    for i, npz_file in enumerate(npz_files):
        print(f"Loading file {i + 1}/{len(npz_files)}: {npz_file}")

        # 仅加载当前 npz 文件
        data, labels = load_npz_files_SHHS([npz_file], datatype=data_type_mapping[datatype], two_d=two_d)

        def data_big_group(d: np.ndarray) -> np.ndarray:
            """
            将数据分块，防止数据增强时发生数据泄漏
            """
            return_raw = np.array([])
            return_sep = np.array([])
            beg = 0
            while (beg + stride) <= d[0].shape[0]:
                if datatype in [1, 3]:
                    raw = d[0][beg:beg + stride, :]
                    raw = raw.reshape((1, 1, stride, 3000)).astype(np.float32)  # 改成 float32 降低内存
                else:
                    raw = None

                if datatype in [2, 3]:
                    sep = d[1][beg:beg + stride, :]
                    sep = sep.reshape((1, stride, 29, 128)).astype(np.float32)  # 改成 float32
                else:
                    sep = None

                return_raw = raw if beg == 0 else np.append(return_raw, raw, axis=0)
                return_sep = sep if beg == 0 else np.append(return_sep, sep, axis=0)
                beg += stride

            if datatype == 2:  return_raw = None
            if datatype == 1:  return_sep = None

            return return_raw, return_sep

        def label_big_group(labels: np.ndarray) -> np.ndarray:
            """
            将标签分块，防止数据增强时发生数据泄漏
            """
            return_labels = np.array([])
            beg = 0
            while (beg + stride) <= len(labels):
                y = labels[beg: beg + stride]
                y = y[np.newaxis, ...]  # 添加维度
                return_labels = y if beg == 0 else np.concatenate((return_labels, y), axis=0)
                beg += stride
            return return_labels

        # 处理数据
        raw, spect = zip(*map(data_big_group, data))
        labels = list(map(label_big_group, labels))

        # 生成 SleepData 实例
        for r, s, l in zip(raw, spect, labels):
            if datatype == 1:
                datasets.append(SleepData(raw_data=r, spectrogram=None, labels=l))
            elif datatype == 2:
                datasets.append(SleepData(raw_data=None, spectrogram=s, labels=l))
            elif datatype == 3:
                datasets.append(SleepData(raw_data=r, spectrogram=s, labels=l))

        del data, labels, raw, spect  # 释放内存
        import gc
        gc.collect()

    return datasets


# 定义新的数据获取方法


get_raw_data = partial(_get_datasets, datatype=1)
get_spectrogram_data = partial(_get_datasets, datatype=2)
get_all_data = partial(_get_datasets, datatype=3)

from torch.utils.data import IterableDataset, DataLoader
import numpy as np
from utils.file_loader_shhs import load_npz_files_SHHS
from utils.data import SleepData

class LazySleepDataset(IterableDataset):
    def __init__(self, npz_files, datatype=3, stride=35, two_d=True):
        self.npz_files = npz_files
        self.datatype = datatype
        self.stride = stride
        self.two_d = two_d

    def load_data(self, npz_file):
        """ 逐个加载 .npz 文件，防止一次性加载过多数据 """
        data, labels = load_npz_files_SHHS([npz_file], datatype=data_type_mapping[self.datatype], two_d=self.two_d)

        for d, label in zip(data, labels):
            for raw, sep in self.data_big_group(d):
                for y in self.label_big_group(label):
                    sleep_data = SleepData(raw_data=raw, spectrogram=sep, labels=y)
                    sleep_data.normalization()
                    yield (
                        {
                            "raw": torch.tensor(sleep_data.raw_data,
                                                dtype=torch.float32) if sleep_data.raw_data is not None
                            else torch.zeros((1, 1, self.stride, 3000), dtype=torch.float32),
                            "spectrogram": torch.tensor(sleep_data.spectrogram,
                                                        dtype=torch.float32) if sleep_data.spectrogram is not None
                            else torch.zeros((1, self.stride, 29, 128), dtype=torch.float32)
                        },
                        torch.tensor(sleep_data.labels, dtype=torch.long)
                    )

    def data_big_group(self, d):
        """ 逐步加载 EEG 数据 """
        beg = 0
        while (beg + self.stride) <= d[0].shape[0]:
            raw = d[0][beg:beg + self.stride, :].astype(np.float32).reshape((1, 1, self.stride, 3000))
            sep = d[1][beg:beg + self.stride, :].astype(np.float32).reshape((1, self.stride, 29, 128))
            beg += self.stride
            yield raw, sep

    def label_big_group(self, labels):
        """ 逐步加载标签 """
        beg = 0
        while (beg + self.stride) <= len(labels):
            y = labels[beg: beg + self.stride][np.newaxis, ...]
            beg += self.stride
            yield y

    def __iter__(self):
        """ 按需加载数据 """
        for npz_file in self.npz_files:
            yield from self.load_data(npz_file)  # **逐个加载文件**


if __name__ == '__main__':
    directory = '../data/ISRUC/ISRUC_S1/npzs/'
    datalist = [os.path.join(directory, file) for file in os.listdir(directory) if file.endswith('.npz')]
    dateset = get_all_data(datalist)

    print()
