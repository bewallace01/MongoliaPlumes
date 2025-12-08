"""
Evaluate a trained classification model on a specified split (default: test).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data_loader import PlumeDataset, load_split_image_list


def build_transforms(img_size: int) -> transforms.Compose:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_model(model_name: str) -> nn.Module:
    return timm.create_model(model_name, pretrained=False, num_classes=1, in_chans=3)


def compute_metrics(outputs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> Dict[str, float]:
    probs = torch.sigmoid(outputs)
    preds = (probs >= 0.5).int()
    targets_int = targets.int()

    tp = torch.sum((preds == 1) & (targets_int == 1)).item()
    tn = torch.sum((preds == 0) & (targets_int == 0)).item()
    fp = torch.sum((preds == 1) & (targets_int == 0)).item()
    fn = torch.sum((preds == 0) & (targets_int == 1)).item()

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
    }


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    labels_file = Path(args.labels)
    split_file = Path(args.split_file)
    image_root = Path(args.image_root)
    checkpoint_path = Path(args.checkpoint)

    split_names = load_split_image_list(split_file, args.split)

    dataset = PlumeDataset(
        labels_file=labels_file,
        image_root=image_root,
        image_names=split_names,
        include_masks=False,
        transforms=build_transforms(args.img_size),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_model(args.model)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state.get("model_state", state))
    model.to(device)
    model.eval()

    total = 0
    correct = 0
    aggregated = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

    with torch.no_grad():
        for images, target in dataloader:
            images = images.to(device, non_blocking=True)
            labels = target["label"].to(device, non_blocking=True).unsqueeze(1)

            outputs = model(images)
            metrics = compute_metrics(outputs, labels, eps=args.eps)
            batch_size = images.size(0)

            total += batch_size
            correct += ((torch.sigmoid(outputs) >= 0.5).int() == labels.int()).sum().item()
            for key in aggregated:
                aggregated[key] += metrics[key] * batch_size

    if total == 0:
        print("No samples available for evaluation split.")
        return

    averaged = {key: aggregated[key] / total for key in aggregated}
    averaged["accuracy"] = correct / total  # ensure exact accuracy from predictions

    print(f"Results for split '{args.split}' ({total} samples):")
    for key, value in averaged.items():
        print(f"  {key}: {value:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained plume classification model.")
    parser.add_argument("--labels", default="all_labels.json", help="Path to merged labels JSON.")
    parser.add_argument(
        "--split-file",
        default="train_test_split.json",
        help="Path to JSON file containing data splits.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--image-root",
        default="labeling_data/media",
        help="Directory containing plume imagery.",
    )
    parser.add_argument(
        "--checkpoint",
        default="data/models/classifier/classifier_best.pt",
        help="Checkpoint file produced by train_classifier.py.",
    )
    parser.add_argument(
        "--model",
        default="convnext_large_in22k",
        help="Backbone/model identifier used during training.",
    )
    parser.add_argument("--img-size", type=int, default=320, help="Input size used during training.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for evaluation.")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader workers.")
    parser.add_argument("--eps", type=float, default=1e-6, help="Numerical stability constant.")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())


