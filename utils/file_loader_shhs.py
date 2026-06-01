import numpy as np
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import butter, lfilter
import os


def load_npz_file(npz_file_name: str, data_type: str = "all") -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Load training and validation data from a single npz file.
    :param npz_file_name: (str)
    :param data_type:"raw" / "spectrogram" / "all"
    :return: 数据 (raw 或 spectrogram 或两者), 标签, 和采样率
    """
    sampling_rate = 100
    print(f"Loading {npz_file_name}.")
    data = np.load(npz_file_name)
    if data_type == "raw" or data_type == "all":
        x = data["x"]  # raw_data
        # 低通滤波
        nyquist = 200 / 2
        cutoff = 50 / nyquist
        b, a = butter(5, cutoff, btype='low')
        filtered_data = np.empty(x.shape)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                filtered_data[i, j, :] = lfilter(b, a, x[i, j, :])
        # 下采样
        x = filtered_data
        x = np.transpose(x, (0, 2, 1))  # (ne, 3000, nc)

    if data_type == "raw":
        return (x, None), data["y"], sampling_rate

    elif data_type == "spectrogram":
        x2 = data["x2"]  # spectrogram
        return (None, x2), data["y"], sampling_rate

    elif data_type == "all":
        x2 = data["x2"]
        return (x, x2), data["y"], sampling_rate

    else:
        raise ValueError("Invalid data_type. Must be 'raw', 'spectrogram', or 'all'.")

def load_npz_files(
        npz_files: List[str],
        workers: int = 2,
        two_d: bool = True,
        datatype: str = "all",
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Load data and labels for training and validation.
    Note that we default use 3 channels, if that's changed, need to change the axes stuff code.
    :param two_d: denote data's dimension is adapted by Conv2D else Conv1D.
    :param workers: size of threads pool.
    :param npz_files_name: a list of str contains npz files' name.
    :return: the list of chosen PSG data and labels. Returning with `npz_files_name`'s order.
    """
    assert len(npz_files) > 0
    data_list, label_list, fs_list = [], [], []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # 并发加载 NPZ 文件
        for record in executor.map(lambda f: load_npz_file(f, datatype), npz_files):
            if datatype == "all": data_list.append((record[0][0].astype(np.float32),record[0][1].astype(np.float32)))
            elif datatype == "raw": data_list.append((record[0][0].astype(np.float32),None))
            elif datatype == "sppectrogram": data_list.append((None, record[0][1].astype(np.float32)))
            label_list.append(record[1].astype(np.int32))
            fs_list.append(record[2])

    if len(set(fs_list)) != 1:
        raise ValueError("Mismatch in sampling rates across files.")

    # 然后根据 `two_d` 标志进行 2D 或 1D 形状变换
    if data_list[0] is not None:  # "raw" or "all"
        raw_data_list = [data[0] for data in data_list]
        if two_d:
            raw_data_list = [x[:, np.newaxis, np.newaxis, :, :] for x in raw_data_list]
        else:
            raw_data_list = [x[:, np.newaxis, ...] for x in raw_data_list]
        for i in range(len(data_list)):
            data_list[i] = (raw_data_list[i], data_list[i][1])

    print(f"load {len(data_list)} files totally.")
    print(f"raw data shape {np.array(data_list[0][0]).shape}   spectrogram shape {np.array(data_list[0][1]).shape}")
    return data_list, label_list



def load_npz_file_SHHS(npz_file_name: str, data_type: str = "all") -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Load training and validation data from a single npz file.
    :param npz_file_name: (str)
    :param data_type:"raw" / "spectrogram" / "all"
    :return: 数据 (raw 或 spectrogram 或两者), 标签, 和采样率
    """
    sampling_rate = 100
    print(f"Loading {npz_file_name}.")
    data = np.load(npz_file_name)
    if data_type == "raw" or data_type == "all":
        x = data["x"]  # raw_data
        # 低通滤波
        nyquist = 200 / 2
        cutoff = 50 / nyquist
        b, a = butter(5, cutoff, btype='low')
        filtered_data = np.empty(x.shape)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                filtered_data[i, j, :] = lfilter(b, a, x[i, j, :])
        # 下采样
        x = filtered_data[:, :, ::2]
        x = np.transpose(x, (0, 2, 1))  # (ne, 3000, nc)

    if data_type == "raw":
        return (x, None), data["y"], sampling_rate

    elif data_type == "spectrogram":
        x2 = data["x2"]  # spectrogram
        return (None, x2), data["y"], sampling_rate

    elif data_type == "all":
        x2 = data["x2"]
        return (x, x2), data["y"], sampling_rate

    else:
        raise ValueError("Invalid data_type. Must be 'raw', 'spectrogram', or 'all'.")

def load_npz_files_SHHS(
        npz_files: List[str],
        datatype="all",
        workers: int = 2,
        two_d: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:

    assert len(npz_files) > 0
    data_list, label_list, fs_list = [], [], []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # 并发加载 NPZ 文件
        for record in executor.map(lambda f: load_npz_file(f, datatype), npz_files):
            if datatype == "all": data_list.append((record[0][0].astype(np.float32), record[0][1].astype(np.float32)))
            elif datatype == "raw": data_list.append((record[0][0].astype(np.float32), None))
            elif datatype == "spectrogram": data_list.append((None, record[0][1].astype(np.float32)))
            label_list.append(record[1].astype(np.int32))
            fs_list.append(record[2])

    if len(set(fs_list)) != 1:
        raise ValueError("Mismatch in sampling rates across files.")

    # 然后根据 `two_d` 标志进行 2D 或 1D 形状变换
    if data_list[0][0] is not None:  # "raw" or "all"
        raw_data_list = [data[0] for data in data_list]
        if two_d:
            raw_data_list = [x[:, np.newaxis, np.newaxis, :, :] for x in raw_data_list]
        else:
            raw_data_list = [x[:, np.newaxis, ...] for x in raw_data_list]
        for i in range(len(data_list)):
            data_list[i] = (raw_data_list[i], data_list[i][1])

    print(f"raw data shape {np.array(data_list[0][0]).shape}   spectrogram shape {np.array(data_list[0][1]).shape}")
    return data_list, label_list


if __name__ == '__main__':
    directory = '../data/SHHS/npzs/'
    datalist = [os.path.join(directory, file) for file in os.listdir(directory) if file.endswith('.npz')]
    load_npz_files_SHHS(datalist)