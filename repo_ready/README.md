# Mongolia Plume Detection

This folder contains the core scripts and configuration files for training and
evaluating plume classification and segmentation models on the Mongolia PM₂.₅
dataset.

## Contents

- `scripts/`
  - `data_loader.py` – dataset utilities for loading Label Studio exports and
generating PyTorch datasets.
  - `split_train_test.py` – creates a reproducible train/val/test split from the
merged label export.
  - `split_labels.py` – uses the split file to generate per-split label JSONs.
  - `merge_label_exports.py` – merges multiple Label Studio exports together.
  - `train_classifier.py` – fine-tunes a timm backbone for plume
classification.
  - `train_segmentation.py` – trains a DeepLabV3 segmentation model.
  - `calculate_iou.py` – computes IoU/Dice statistics for single or paired
label exports.
- `train_test_split.json` – example split file generated for the project.
- `labeling_config.xml` – Label Studio labeling interface configuration.
- `requirements.txt` – Python dependencies for running the scripts.

## Usage

1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Merge Label Studio exports: `python scripts/merge_label_exports.py all_labels.json export1.json export2.json ...`.
4. Create train/val/test splits: `python scripts/split_train_test.py` then
`python scripts/split_labels.py all_labels.json train_test_split.json`.
5. Train the classifier and segmentation models using the respective scripts.
6. Evaluate segmentation IoU with `python scripts/calculate_iou.py`.

See the inline comments in each script for additional details and optional
arguments.
