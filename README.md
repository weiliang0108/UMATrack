# UMATrack

PyTorch implementation of **A Novel Lightweight Siamese-like Tracker Based on Transformers with Unidirectional Mixed Attention**.

UMATrack is a lightweight single-object tracker. This repository contains training and evaluation code for the offline and online variants:

- `UMATrack`
- `UMATrack_online`

## Release Status

This repository currently provides the core training and evaluation code. Additional code will be supplemented in future updates.

## Repository Structure

```text
UMATrack/
|-- experiments/              # YAML experiment configs
|-- lib/
|   |-- config/               # Config loaders
|   |-- models/UMATrack/      # Model definitions
|   |-- train/                # Training pipeline
|   `-- test/                 # Evaluation pipeline
|-- tracking/                 # Entry scripts for testing and result analysis
|-- pretrained_networks/      # Backbone pretrained weights
|-- external/                 # External evaluation/toolkit code
|-- requirements.txt
`-- README.md
```

## Environment

The code has been tested with:

- Python 3.9
- PyTorch 2.4.0
- CUDA 12.4

Install PyTorch following the official instructions for your CUDA version, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Some external benchmark toolkits may require extra packages depending on the dataset or evaluation protocol.

## Path Configuration

Training and evaluation read local paths from:

- `lib/train/admin/local.py`
- `lib/test/evaluation/local.py`

For a clean setup, copy the example files and edit the paths:

```bash
cp lib/train/admin/local.py.example lib/train/admin/local.py
cp lib/test/evaluation/local.py.example lib/test/evaluation/local.py
```

You can also set the dataset root with an environment variable:

```bash
export UMATRACK_DATA_ROOT=/path/to/datasets
```

On Windows PowerShell:

```powershell
$env:UMATRACK_DATA_ROOT="D:\Datasets\Tracking"
```

## Data Preparation

Download the required public datasets from their official websites:

- [TrackingNet](https://github.com/SilvioGiancola/TrackingNet-devkit)
- [GOT-10k](http://got-10k.aitestunion.com/)
- [COCO](https://cocodataset.org/)
- [LaSOT](http://vision.cs.stonybrook.edu/~lasot/)

Recommended directory layout:

```text
datasets/
|-- trackingnet/
|   |-- TRAIN_0/
|   |-- TRAIN_1/
|   |-- ...
|   |-- TRAIN_11/
|   `-- TEST/
|-- got10k/
|   |-- train/
|   |-- val/
|   `-- test/
|-- coco/
|   |-- annotations/
|   `-- train2017/
`-- LaSOT/
    |-- airplane/
    |   |-- airplane-1/
    |   `-- airplane-2/
    |-- basketball/
    |-- bear/
    `-- ...
```

If you use LMDB datasets, update the corresponding `*_lmdb_dir` / `*_lmdb_path` entries in the local config files.

## Pretrained Weights

Backbone pretrained weights should be placed under `pretrained_networks/`.

The default configs expect:

```text
pretrained_networks/efficientvit_m4.pth
```

Tracker checkpoints used for evaluation should be placed under:

```text
checkpoint/checkpoints/train/<tracker_name>/<config_name>/
```

For example:

```text
checkpoint/checkpoints/train/UMATrack_online/baseline/UMATrackOnlineScore_ep0042.pth.tar
```

## Training

Train the default GOT-10k configuration:

```bash
python lib/train/run_training.py \
  --script UMATrack \
  --config baseline_got \
  --save_dir ./checkpoint \
  --gpu_id 0
```

Train the online variant:

```bash
python lib/train/run_training.py \
  --script UMATrack_online \
  --config baseline_got \
  --save_dir ./checkpoint \
  --gpu_id 0
```

Useful options:

- `--use_lmdb 1`: use LMDB datasets.
- `--seed 88`: set the base random seed.
- `--local_rank`: enable distributed training when launched with PyTorch distributed utilities.

## Evaluation

Run the online tracker on LaSOT:

```bash
python tracking/test.py \
  --tracker_name UMATrack_online \
  --tracker_param baseline \
  --dataset_name lasot \
  --params__model UMATrackOnlineScore_ep0050.pth.tar \
  --params__search_area_scale 4.5 \
  --threads 8 \
  --num_gpus 1 \
  --gpu_id 0
```

Run the offline tracker:

```bash
python tracking/test.py \
  --tracker_name UMATrack \
  --tracker_param baseline \
  --dataset_name lasot \
  --params__model UMATrack_ep0500.pth.tar \
  --threads 8 \
  --num_gpus 1 \
  --gpu_id 0
```