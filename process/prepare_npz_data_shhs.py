import mne
import numpy as np
import os
import xml.etree.ElementTree as ET
import argparse
from scipy.signal import butter, lfilter, spectrogram


def read_xml_stages(xml_file_path):
    # Parse XML files to extract sleep stage data.
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
    stages = []

    valid_stages = {'0', '1', '2', '3', '4'}

    for scored_event in root.findall('.//ScoredEvent'):
        event_type = scored_event.find('EventType').text
        if event_type == 'Stages|Stages':
            event_concept = scored_event.find('EventConcept').text
            stage = event_concept.split('|')[-1]  # Extract the number after '|'.
            if stage == '4':
                stage = '3'
            elif stage == '5':
                stage = '4'

            if stage not in valid_stages:
                raise ValueError(f"Unexpected stage value: {stage}")

            duration = float(scored_event.find('Duration').text)
            repeat_times = int(duration / 30)  # Count repetitions.
            stages.extend([int(stage)] * repeat_times)  # Repeat the sleep phase the appropriate number of times and add to the list.

    return np.array(stages)


# 计算频谱图
def compute_spectrogram(data_epochs, fs, win_size,overlap):  # data[]    fs = 100/win_size = 2/

    # 设计低通滤波器
    lowpass_cutoff = 50
    nyquist = 200 / 2
    cutoff = lowpass_cutoff / nyquist  # 归一化截止频率
    b, a = butter(5, cutoff, btype='low')

    num_epochs = data_epochs.shape[0]
    nfft = nfft = 2 ** int(np.ceil(np.log2(win_size * fs)))
    spectrogram_data = np.zeros((num_epochs, 29, nfft // 2))

    for i, epoch in enumerate(data_epochs):
        f, t, Sxx = spectrogram(epoch, fs, window='hamming', nperseg=win_size * fs,
                                noverlap=overlap * fs, nfft=nfft)
        Sxx = Sxx[:, :128]
        Sxx_log = 20 * np.log10(np.abs(Sxx) + 1e-8)  # 避免 log(0)
        spectrogram_data[i, :, :] = Sxx_log.T.squeeze()
    return spectrogram_data


def raw_data_prepare(edf_file_path, channels, epoch_duration, fs):
    raw = mne.io.read_raw_edf(edf_file_path, preload=True)
    raw.pick_channels(channels, ordered=True)
    raw.resample(100, npad="auto")
    raw.filter(l_freq=0.3, h_freq=40, picks="EEG")


    # Split Epochs.
    events = mne.make_fixed_length_events(raw, duration=epoch_duration)
    epochs = mne.Epochs(raw, events, tmin=0, tmax=epoch_duration - 1 / fs, baseline=None, preload=True)
    epoch_data = epochs.get_data()  # shape: (n_epochs, 1, n_samples) (1084,3000)

    # ✅ 放大信号，匹配 SleepEDF
    epoch_data *= 100.0

    return epoch_data


def process_edf_file(edf_file_path, xml_file_path, channels, npzpath):
    # Read EDF files.
    print(edf_file_path)

    # Set Epochs parameter: 30 seconds per Epoch.
    epoch_duration = 30  # 30 seconds
    fs = 100  # 100 Hz
    win_size = 2
    overlap = 1

    # xml_stages
    try:
        sleep_stages = read_xml_stages(xml_file_path)
        print(sleep_stages.shape)  # (1084,)
    except ValueError:
        return

    # raw data
    raw_data = raw_data_prepare(edf_file_path, channels, epoch_duration, fs)
    print(raw_data.shape)

    spectrogram = compute_spectrogram(raw_data, fs, win_size, overlap)
    print(spectrogram.shape)


    np.savez(npzpath, x=raw_data, x2=spectrogram, y=sleep_stages)

    print(
        f"Raw data shape : {raw_data.shape}, spectrogram shape：{spectrogram.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edf_dir", "-e", type=str,
                        default=r"../../../data/shhs/polysomnography/edfs/shhs1",
                        help="File path to the edf file")
    parser.add_argument("--xml_dir", "-x", type=str,
                        default=r"../../../data/shhs/polysomnography/annotations-events-nsrr/shhs1",
                        help="File path to the xml file.")
    parser.add_argument("--select_ch", '-s', type=list,
                        default=[
                            'EEG'
                        ],
                        help="choose the channels for training.")
    args = parser.parse_args()
    edf_path = args.edf_dir
    xml_path = args.xml_dir
    channels = args.select_ch
    xml_files = {}
    with open("../shhs1_329.txt", "r") as f:
        selected_files = set(line.strip() for line in f)
    # collect all the .xml files.
    for file in os.listdir(xml_path):
        if file.endswith('.xml'):
            xml_file_key = file[:12]
            xml_files[xml_file_key] = os.path.join(xml_path, file)

    # Iterates through all .edf files and looks for matching .xml files.
    for file in os.listdir(edf_path):
        if file.endswith('.edf'):
            edf_file_key = file[:12]
            edf_file_path = os.path.join(edf_path, file)
            xml_file_path = xml_files.get(edf_file_key)
            npz_file_path = os.path.join("E:/data/shhs/polysomnography/npzs/shhs1", f"{edf_file_key}.npz")
            if edf_file_key in selected_files:
                if xml_file_path:
                    process_edf_file(edf_file_path, xml_file_path, channels, npz_file_path)
                else:
                    print(f"Corresponding XML file not found : {edf_file_key}.xml")


if __name__ == '__main__':
    main()