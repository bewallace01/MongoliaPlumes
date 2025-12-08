"""
Training script for the plume classification model.

This script fine-tunes a high-capacity ImageNet-pretrained backbone (via timm)
for binary plume detection. It supports:

* Loading train/validation splits created by ``split_labels.py``.
* Data augmentation tailored for smoke/plume imagery.
* Class-balancing through a weighted sampler and weighted BCE loss.
* Automatic mixed precision (AMP) training.
* Metrics: accuracy, precision, recall, F1.
* Checkpointing of the best validation model.

Example usage
-------------

    python scripts/train_classifier.py \\
        --labels all_labels.json \\
        --split-file train_test_split.json \\
        --image-root labeling_data/media \\
        --output-dir data/models/classifier \\
        --model convnext_large_in22k \\
        --img-size 512 \\
        --epochs 50
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from torch.cuda import amp
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from data_loader import PlumeDataset, load_split_image_list


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.1)),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, eval_tf


def build_dataloaders(
    labels_file: Path,
    split_file: Path,
    image_root: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    train_names = load_split_image_list(split_file, "train")
    val_names = load_split_image_list(split_file, "validation")

    train_tf, eval_tf = build_transforms(img_size)

    train_dataset = PlumeDataset(
        labels_file=labels_file,
        image_root=image_root,
        image_names=train_names,
        include_masks=False,
        transforms=train_tf,
    )

    val_dataset = PlumeDataset(
        labels_file=labels_file,
        image_root=image_root,
        image_names=val_names,
        include_masks=False,
        transforms=eval_tf,
    )

    class_counts = {0: 0, 1: 0}
    sample_weights = []
    for name in train_dataset.image_names:
        label = train_dataset.get_label_for_image(name)
        class_counts[label] += 1
    total = sum(class_counts.values())
    # avoid div by zero
    class_weights = {
        0: total / (2.0 * class_counts[0]) if class_counts[0] > 0 else 1.0,
        1: total / (2.0 * class_counts[1]) if class_counts[1] > 0 else 1.0,
    }
    for name in train_dataset.image_names:
        label = train_dataset.get_label_for_image(name)
        sample_weights.append(class_weights[label])
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader, class_counts


def build_model(model_name: str, num_classes: int = 1) -> nn.Module:
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes, in_chans=3)
    return model


def compute_class_metrics(outputs: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    probs = torch.sigmoid(outputs)
    preds = (probs >= 0.5).int()
    targets_int = targets.int()

    tp = torch.sum((preds == 1) & (targets_int == 1)).item()
    tn = torch.sum((preds == 0) & (targets_int == 0)).item()
    fp = torch.sum((preds == 1) & (targets_int == 0)).item()
    fn = torch.sum((preds == 0) & (targets_int == 1)).item()

    epsilon = 1e-6
    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)
    f1 = 2 * precision * recall / (precision + recall + epsilon)
    acc = (tp + tn) / (tp + tn + fp + fn + epsilon)

    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": acc}


def train(
    args: argparse.Namespace,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    labels_file = Path(args.labels)
    split_file = Path(args.split_file)
    image_root = Path(args.image_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, class_counts = build_dataloaders(
        labels_file=labels_file,
        split_file=split_file,
        image_root=image_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print("Class counts (train):", class_counts)

    model = build_model(args.model, num_classes=1)
    model.to(device)

    neg = class_counts[0]
    pos = class_counts[1]
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    scaler = amp.GradScaler(enabled=args.amp)

    best_f1 = -math.inf
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_outputs = []
        train_targets = []

        for images, target in train_loader:
            images = images.to(device, non_blocking=True)
            labels = target["label"].to(device, non_blocking=True)

            optimizer.zero_grad()
            with amp.autocast(enabled=args.amp):
                outputs = model(images).squeeze(1)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            train_outputs.append(outputs.detach().cpu())
            train_targets.append(labels.detach().cpu())

        train_loss /= len(train_loader.dataset)
        train_outputs = torch.cat(train_outputs)
        train_targets = torch.cat(train_targets)
        train_metrics = compute_class_metrics(train_outputs, train_targets)

        model.eval()
        val_loss = 0.0
        val_outputs = []
        val_targets = []

        with torch.no_grad():
            for images, target in val_loader:
                images = images.to(device, non_blocking=True)
                labels = target["label"].to(device, non_blocking=True)

                outputs = model(images).squeeze(1)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                val_outputs.append(outputs.cpu())
                val_targets.append(labels.cpu())

        val_loss /= len(val_loader.dataset)
        val_outputs = torch.cat(val_outputs)
        val_targets = torch.cat(val_targets)
        val_metrics = compute_class_metrics(val_outputs, val_targets)

        scheduler.step()

        log_entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "train_accuracy": train_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(log_entry)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f} | Val Recall: {val_metrics['recall']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_path = output_dir / "classifier_best.pt"
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_f1": best_f1}, best_path)
            print(f"  -> Saved new best model to {best_path} (F1={best_f1:.4f})")

        history_path = output_dir / "training_history.json"
        with history_path.open("w") as f:
            json.dump(history, f, indent=2)

    print("Training complete.")
    print(f"Best validation F1: {best_f1:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train plume classification model.")
    parser.add_argument("--labels", default="all_labels.json", help="Merged labels file.")
    parser.add_argument("--split-file", default="train_test_split.json", help="Train/val/test split file.")
    parser.add_argument("--image-root", default="labeling_data/media", help="Image directory.")
    parser.add_argument("--output-dir", default="data/models/classifier", help="Directory for checkpoints/logs.")
    parser.add_argument("--model", default="convnext_large_in22k", help="Backbone name from timm.")
    parser.add_argument("--img-size", type=int, default=512, help="Input image size (after resize/crop).")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for optimizer.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    train(args)

