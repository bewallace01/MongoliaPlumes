# Waste Plume Detection Using High-Resolution Satellite Imagery

This project reproduces and validates a machine learning methodology for detecting and segmenting waste burning plumes using high-resolution satellite imagery, following Scott et al. (2023).

## Project Overview

We implement two deep learning models:
- **Binary Classification**: Identifies plume presence in satellite images
- **Semantic Segmentation**: Delineates plume boundaries pixel-by-pixel

Using 110 manually annotated Planet Labs satellite images (3 m/pixel) from 2024–2025, we achieve:
- Classification F1 score: 0.93
- Segmentation IoU: 0.44

## Repository Structure

- `scripts/`: Core training and evaluation scripts
- `figures/`: Generated training curves and evaluation figures
- `data/models/`: Training history JSON files (model checkpoints excluded from git due to size)
- `labeling_data/export/`: Label Studio export files
- `all_labels.json`: Merged annotation labels
- `train_test_split.json`: Dataset split configuration

## Core Scripts

The repository contains only the essential scripts for model training and evaluation:

- `scripts/data_loader.py`: Data loading utilities for classification and segmentation datasets
- `scripts/train_classifier.py`: Classification model training (ConvNeXt Large)
- `scripts/train_segmentation.py`: Segmentation model training (DeepLabV3+ with ResNet-101)
- `scripts/evaluate_classifier.py`: Classification model evaluation
- `scripts/evaluate_segmentation.py`: Segmentation model evaluation
- `scripts/split_train_test.py`: Utility to create train/validation/test splits

## Requirements

See `requirements.txt` for Python package dependencies.

## Reference

Scott, S. R., Hailemariam, P. E., Bhave, P. V., Bergin, M. H., & Carlson, D. E. (2023). Identifying Waste Burning Plumes Using High-Resolution Satellite Imagery and Machine Learning: A Case Study in the Maldives. *Environmental Science & Technology Letters*, 10(8), 642–648. https://doi.org/10.1021/acs.estlett.3c00225
