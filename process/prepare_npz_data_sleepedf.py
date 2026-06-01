import argparse
import datetime
import glob
import math
import ntpath
import os
import shutil
import numpy as np
import pandas
from mne.io import read_raw_edf
from edf_header_reader import BaseEDFReader
from scipy.signal import butter, filtfilt, spectrogram, firwin, resample

W = 0
N1 = 1
N2 = 2
N3 = 3
REM = 4
UNKNOWN = 5


stage_dict = {
    "W": W,
    "N1": N1,
    "N2": N2,
    "N3": N3,
    "REM": REM,
    "UNKNOWN": UNKNOWN
}


class_dict = {
    0: "W",
    1: "N1",
    2: "N2",
    3: "N3",
    4: "REM",
    5: "UNKNOWN"
}


ann2label = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
    "Sleep stage ?": 5,
    "Movement time": 5
}

EPOCH_SEC_SIZE = 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edf_dir", "-e", type=str,
                        default=r"C:/data/sleepedf/edfs",
                        help="File path to the edf file")
    parser.add_argument("--output_dir", "-o", type=str,
                        default=r"c:/data/sleepedf/npzs",
                        help="Directory where to save outputs.")
    parser.add_argument("--select_ch", '-s', type=list,
                        default=[
                            "EEG Fpz-Cz"
                        ],
                        help="choose the channels for training.")
    args = parser.parse_args()

    # output_dir
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    else:
        shutil.rmtree(args.output_dir)
        os.makedirs(args.output_dir)

    # Select channels
    select_ch: list = args.select_ch

    # Read raw and annotation EDF files.
    psg_fnames = glob.glob(os.path.join(args.edf_dir, "*PSG.edf"))    # list
    ann_fnames = glob.glob(os.path.join(args.edf_dir, "*Hypnogram.edf"))
    psg_fnames.sort()
    ann_fnames.sort()
    psg_fnames = np.asarray(psg_fnames)
    ann_fnames = np.asarray(ann_fnames)
    print(len(psg_fnames))

    for i, file in enumerate(psg_fnames):
        raw = read_raw_edf(file, preload=True, stim_channel=None)
        raw.resample(100, npad="auto")  # 采样率调整到 100Hz
        raw.filter(l_freq=0.3, h_freq=40, picks= "EEG Fpz-Cz")  # 0.3-40Hz 低通滤波
        sampling_rate = raw.info['sfreq']

        raw_ch_df = raw.to_data_frame(scalings=100.0)[select_ch]    #取出脑电数据
        if not isinstance(raw_ch_df, pandas.DataFrame):
            raw_ch_df = raw_ch_df.to_frame()
        raw_ch_df.set_index(np.arange(len(raw_ch_df)))

        with open(file, 'r', encoding='iso-8859-1') as f:
            reader_raw = BaseEDFReader(f)
            reader_raw.read_header()
            h_raw = reader_raw.header
        raw_start_dt = datetime.datetime.strptime(
            h_raw['date_time'], "%Y-%m-%d %H:%M:%S"
        )

        with open(ann_fnames[i], 'r', encoding='iso-8859-1') as f:
            reader_ann = BaseEDFReader(f)
            reader_ann.read_header()
            h_ann = reader_ann.header
            _, _, ann = list(zip(*reader_ann.records()))
            ann_start_dt = datetime.datetime.strptime(
            h_raw['date_time'], "%Y-%m-%d %H:%M:%S"
        )

        assert raw_start_dt == ann_start_dt

        # Generate label and remove indices
        remove_idx = []  # indices of the data that will be removed
        labels = []  # indices of the data that have labels
        label_idx = []
        for a in ann[0]:
            onset_sec, duration_sec, ann_char = a
            ann_str = "".join(ann_char)
            label = ann2label[ann_str]
            if label != UNKNOWN:
                if duration_sec % EPOCH_SEC_SIZE != 0:
                    raise Exception("Someting wrong")
                duration_epoch = int(duration_sec / EPOCH_SEC_SIZE)
                label_epoch = np.ones(duration_epoch, dtype=np.int_) * label
                labels.append(label_epoch)
                idx = int(onset_sec * sampling_rate) + \
                      np.arange(duration_sec * sampling_rate, dtype=np.int_)
                label_idx.append(idx)

                print(f"Include onset:{onset_sec}, \
                        duration:{duration_sec}, \
                        label:{label}, ({ann_str})")
            else:
                idx = int(onset_sec * sampling_rate) + \
                    np.arange(duration_sec * sampling_rate, dtype=np.int_)
                remove_idx.append(idx)

                print(f"Remove onset:{onset_sec}, \
                        duration:{duration_sec}, \
                        label:{label}, ({ann_str})")

        labels = np.hstack(labels)   # (7950000,)


        print(f'before remove unwanted: {np.arange(len(raw_ch_df)).shape}')
        if len(remove_idx) > 0:
            remove_idx = np.hstack(remove_idx)
            select_idx = np.setdiff1d(np.arange(len(raw_ch_df)), remove_idx)  # 计算差集 u1 - u2
        else:
            select_idx = np.arange(len(raw_ch_df))
        print(f"after remove unwanted: {select_idx.shape}") # (7950000,)

        # Select only the data with labels
        print(f"before intersect label: {select_idx.shape}")  # (7950000,)
        label_idx = np.hstack(label_idx)
        select_idx = np.intersect1d(select_idx, label_idx)  # np.intersect1d 取交集
        print(f"after intersect label: {select_idx.shape}")  # (7950000,)

        # Remove extra index
        if len(label_idx) > len(select_idx):
            print(f"before remove extra labels: \
                {select_idx.shape}, {labels.shape}")
            extra_idx = np.setdiff1d(label_idx, select_idx)
            # Trim the tail
            if np.all(extra_idx > select_idx[-1]): # 多余的索引都在所需的索引之后，直接剪去尾巴
                # the original code seems wrong.
                n_label_trims = int(math.ceil(
                    len(extra_idx) / (EPOCH_SEC_SIZE * sampling_rate)
                ))
                if n_label_trims != 0:
                    labels = labels[:-n_label_trims] # 找出尾巴有多少个，剪去
            print(f"after remove extra labels: \
                {select_idx.shape}, {labels.shape}")

        # Remove movement and unknown stages if any
        raw_ch = raw_ch_df.values[select_idx]  # df对象通过value 返回numpy 数组

        # Verify that we can split into 30-s epochs
        if len(raw_ch) % (EPOCH_SEC_SIZE * sampling_rate) != 0:
            raise Exception("Something wrong")
        n_epochs = len(raw_ch) / (EPOCH_SEC_SIZE * sampling_rate)

        # Get epochs and their corresponding labels
        x = np.asarray(np.split(raw_ch, int(n_epochs))).astype(np.float32) #(2650, 3000, 1)
        y = labels.astype(np.int32)

        assert len(x) == len(y)

        # Select on sleep periods
        w_edge_min = 30
        nw_idx = np.where(y != stage_dict['W'])[0]
        start_idx = nw_idx[0] - (w_edge_min * 2)
        end_idx = nw_idx[-1] + (w_edge_min * 2)
        if start_idx < 0:
            start_idx = 0
        if end_idx >= len(y):
            end_idx = len(y) - 1
        select_idx = np.arange(start_idx, end_idx+1)
        print(f"Data before selection: {x.shape}, {y.shape}")  #(2650, 3000, 1) (2650,)
        x = x[select_idx]  # (841, 3000, 1)
        x = x.transpose(0, 2, 1)
        y = y[select_idx]  # (841, )
        print(f"Data after selection: {x.shape}, {y.shape}")  # #(841, 3000, 1) (841,)

        epoch_duration = 30  # 30 seconds
        fs = 100  # 100 Hz
        samples_per_epoch = epoch_duration * fs  # Number of samples per Epoch
        win_size = 2
        overlap = 1

        num_epochs = x.shape[0]
        nfft = nfft = 2 ** int(np.ceil(np.log2(win_size * fs)))
        spectrogram_data = np.zeros((num_epochs, 29, nfft // 2 ))

        for i, epoch in enumerate(x):
            f, t, Sxx = spectrogram(epoch, fs, window='hamming', nperseg=win_size * fs,
                                    noverlap=overlap * fs, nfft=nfft)
            Sxx = Sxx[:, :128]
            Sxx_log = 20 * np.log10(np.abs(Sxx) + 1e-8)  # 避免 log(0)
            spectrogram_data[i, :, :] = Sxx_log.T.squeeze()


        # Save
        filename = ntpath.basename(file).replace("-PSG.edf", ".npz")
        save_dict = {
            "x": x,
            'x2': spectrogram_data,
            "y": y,
            "fs": sampling_rate,
            "ch_label": select_ch,
            "header_raw": h_raw,
            "header_annotation": h_ann,
        }

        np.savez_compressed(
            os.path.join(args.output_dir, filename),
            **save_dict
        )  # compress size

        print("\n=======================================\n")






if __name__ == '__main__':
    main()
