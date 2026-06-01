# BTTA

Minimal runnable release for cross-dataset sleep-stage test-time adaptation.

This repository contains the core inference/TTA code, the two default pretrained
checkpoints used by the runner, dataset conversion helpers, and a tiny synthetic
NPZ file for smoke testing the installation. The synthetic file is only for code
verification; use prepared SleepEDF/SHHS-style NPZ files for real experiments.

## Environment

Python 3.9+ is recommended.

```bash
pip install -r requirements.txt
```

For GPU execution, install the PyTorch build that matches your CUDA runtime from
the official PyTorch instructions, then install the remaining packages from
`requirements.txt`.

## Smoke Test

Run the demo on CPU:

```bash
python run_cross_dataset_tta.py ^
  --test_dataset SleepEDF ^
  --test_data_dir examples/demo_npz ^
  --raw_checkpoint pretrained_model/raw_shhs_329.pth ^
  --spect_checkpoint pretrained_model/spect_shhs_329.pth ^
  --output_dir result/tta_experiments ^
  --exp_name demo_smoke ^
  --method noadapt ^
  --subject_limit 1 ^
  --batch_size 1 ^
  --num_workers 0 ^
  --device cpu
```

The command writes metrics and adaptation logs under
`result/tta_experiments/demo_smoke/`.

## Data Format

The runner expects one `.npz` file per subject. Each file should contain:

- `x`: raw EEG epochs with shape `(num_epochs, 1, 3000)`.
- `x2`: spectrogram epochs with shape `(num_epochs, 29, 128)`.
- `y`: integer sleep-stage labels with shape `(num_epochs,)`, using five classes.

The default window size is 35 epochs, so each subject should contain at least 35
epochs.

## Cross-Dataset Run

Example using prepared SHHS NPZ files:

```bash
python run_cross_dataset_tta.py ^
  --train_dataset SleepEDF ^
  --test_dataset SHHS ^
  --test_data_dir data/shhs/npzs ^
  --raw_checkpoint pretrained_model/raw_shhs_329.pth ^
  --spect_checkpoint pretrained_model/spect_shhs_329.pth ^
  --method improved ^
  --batch_size 4 ^
  --num_workers 2 ^
  --device cuda
```

Use `--device cpu` when CUDA is unavailable.

## Repository Contents

- `run_cross_dataset_tta.py`: main online TTA runner.
- `TTA/`: dataset adapter, reliability/pseudo-label logic, metrics, and model wrappers.
- `utils/`: SleepEDF/SHHS-style NPZ loaders.
- `process/`: helpers for converting raw EDF-style data into NPZ inputs.
- `pretrained_model/`: default raw and spectrogram checkpoints needed by the runner.
- `examples/demo_npz/`: synthetic smoke-test input.
