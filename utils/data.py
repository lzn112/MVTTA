import numpy as np
import torch
from torch.utils.data import Dataset



class SleepData(Dataset):
    def __init__(self,  labels: np.ndarray,raw_data: np.ndarray = None, spectrogram: np.ndarray = None):
        """
        初始化 SleepData 对象
        :param raw_data:(n, 1, 3000)
        :param labels: (n,)
        :param spectrogram: (n, 29, 129)
        """
        self.raw_data = raw_data
        self.spectrogram = spectrogram
        self.labels = labels


    def __getitem__(self, idx):
        """
        确保 __getitem__ 返回 (data, label)，其中 data 是一个 dict
        """
        raw = self.raw_data[idx] if self.raw_data is not None else np.zeros((1, 3000), dtype=np.float32)
        spectrogram = self.spectrogram[idx] if self.spectrogram is not None else np.zeros((29, 129), dtype=np.float32)
        label = self.labels[idx]

        # **这里返回的是 (data, label)**
        return {
            "raw": torch.tensor(raw, dtype=torch.float32),
            "spectrogram": torch.tensor(spectrogram, dtype=torch.float32)
        }, torch.tensor(label, dtype=torch.long)

    def __len__(self):
        """
        :return: length of dataset
        """
        if self.raw_data is not None:
            return self.raw_data.shape[0]
        elif self.spectrogram is not None:
            return self.spectrogram.shape[0]

    def  datatype(self):
        if self.raw_data is not None and self.spectrogram is not None:
            return "all"
        elif self.raw_data is not None:
            return "raw"
        elif self.spectrogram is not None:
            return "spectrogram"

    def normalization(self, target="raw"):
        """
        归一化指定类型的数据
        :param target: 目标数据类型，"raw" 或 "spectrogram"
        """
        if self.raw_data is not None:
            self.raw_data -= np.mean(self.raw_data)
            self.raw_data /= np.std(self.raw_data)
        if self.spectrogram is not None:
            # 对数归一化
            self.spectrogram[:] = np.log1p(self.spectrogram - np.min(self.spectrogram) + 1)
            # 逐样本 Min-Max 归一化
            #self.spectrogram =  (self.spectrogram - np.min(self.spectrogram, axis=(1, 2), keepdims=True)) / \
            #(np.max(self.spectrogram, axis=(1, 2), keepdims=True) - np.min(self.spectrogram, axis=(1, 2), keepdims=True))
        if  self.raw_data is  None and self.spectrogram is None:
            raise ValueError(f"{target} data is None. Cannot normalize.")

    def get_labels(self):
        return self.labels


def sleepdata_collate_fn(batch):
    """
    处理 SleepData 数据，转换为 PyTorch batch 格式
    batch: List[({"raw": Tensor, "spectrogram": Tensor}, Tensor)]
    """
    if isinstance(batch[0], SleepData):  # ❌ 如果 batch 里是 SleepData，说明 __getitem__ 没有被调用
        batch = [b.__getitem__(0) for b in batch]  # 强制调用 __getitem__()

    raw_list = []
    spectrogram_list = []
    labels_list = []

    for data, label in batch:
        raw_list.append(data["raw"].squeeze(1))  # 直接使用 Tensor
        spectrogram_list.append(data["spectrogram"].squeeze())  # 直接使用 Tensor
        labels_list.append(label.squeeze())  # 直接使用 Tensor



    return {
        "raw": torch.stack(raw_list),  # (batch_size, 1, 3000)
        "spectrogram": torch.stack(spectrogram_list)  # (batch_size, 29, 129)
    }, torch.stack(labels_list)  # (batch_size, 35)

