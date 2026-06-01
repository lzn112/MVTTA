import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from utils.data import SleepData
from typing import Tuple,List

from utils.file_loader_sleepedf import load_npz_files

data_type_mapping = {
    1: "raw",
    2: "spectrogram",
    3: "all"
}
def _get_datasets(
        npz_files: List[str],
        datatype: int = 3,
        stride: int = 35,
        two_d: bool = True
) -> List[SleepData]:


    data, labels = load_npz_files(
        npz_files,
        datatype=data_type_mapping[datatype],
        two_d=two_d
    )

    def data_big_group(d: np.ndarray) -> np.ndarray:
        """
        A closure to divide data into big groups to prevent
        data leak in data enhancement.
        """
        return_raw = np.array([])
        return_sep = np.array([])
        beg = 0
        while (beg + stride) <= d[0].shape[0]:
            if(datatype in [1,3]):
                raw = d[0][beg:beg + stride, :]
                raw = raw.reshape((1, 1, stride, 3000))
            else:
                raw = [None] * stride
            if datatype in [2, 3]:
                sep = d[1][beg:beg + stride, :]
                sep = sep.reshape((1, stride, 29, 128))
            else:
                sep = [None] * stride

            return_raw = raw if beg == 0 else np.append(return_raw, raw, axis=0)
            return_sep = sep if beg == 0 else np.append(return_sep, sep, axis=0)
            beg += stride

        if datatype == 2:  return_raw = None
        if datatype == 1:  return_sep = None

        return return_raw, return_sep

    def label_big_group(labels: np.ndarray) -> np.ndarray:
        """
        A closure to divide labels into big groups to prevent
        data leak in data enhancement.
        """
        return_labels = np.array([])
        beg = 0
        while (beg + stride) <= len(labels):
            y = labels[beg: beg + stride]
            """y[y == 5] = 4  # 将标签中的5改为4
            y[y == 4] = 3  # 将标签中的4改为3"""
            y = y[np.newaxis, ...]  # 添加新维度进行拼接
            return_labels = y if beg == 0 else np.concatenate(
                (return_labels, y),
                axis=0
            )
            beg += stride
        return return_labels

    with ThreadPoolExecutor(max_workers=2) as executor:
        raw, spect = zip(*executor.map(data_big_group, data))
        # raw, spect = executor.map(data_big_group, data)
        labels = executor.map(label_big_group, labels)

    if datatype == 1:
        datasets = [SleepData(raw_data=r, spectrogram=None, labels=l) for r, s, l in zip(raw, spect, labels)]
    elif datatype == 2:
        datasets = [SleepData(raw_data=None, spectrogram=s, labels=l) for r, s, l in zip(raw, spect, labels)]
    elif datatype == 3:
        datasets = [SleepData(raw_data=r, spectrogram=s, labels=l) for r, s, l in zip(raw, spect, labels)]


    return datasets


get_raw_data = partial(_get_datasets, datatype=1)
get_spectrogram_data = partial(_get_datasets, datatype=2)
get_all_data = partial(_get_datasets,datatype=3)

if __name__ == '__main__':
    directory = '../data/ISRUC/ISRUC_S1/npzs/'
    datalist = [os.path.join(directory, file) for file in os.listdir(directory) if file.endswith('.npz')]
    dateset = get_all_data(datalist)
    print()
