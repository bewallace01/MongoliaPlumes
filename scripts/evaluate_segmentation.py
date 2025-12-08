"""
Evaluate a trained segmentation model on a given split (default: test).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models as tv_models

from data_loader import PlumeSegmentationDataset, load_split_image_list


def build_model(backbone: str = "resnet50", num_classes: int = 1, pretrained: bool = False) -> nn.Module:
    backbone = backbone.lower()

    if backbone == "resnet50":
        weights = (
            tv_models.segmentation.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        )
        backbone_weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        constructor = tv_models.segmentation.deeplabv3_resnet50
        classifier_in_channels = 2048
    elif backbone == "mobilenet_v3":
        weights = tv_models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone_weights = None
        constructor = tv_models.segmentation.deeplabv3_mobilenet_v3_large
        classifier_in_channels = 256
    else:
        weights = (
            tv_models.segmentation.DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        )
        backbone_weights = tv_models.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        constructor = tv_models.segmentation.deeplabv3_resnet101
        classifier_in_channels = 2048

    try:
        model = constructor(weights=weights, weights_backbone=backbone_weights)
    except Exception:
        model = constructor(weights=None, weights_backbone=None)

    model.classifier = tv_models.segmentation.deeplabv3.DeepLabHead(classifier_in_channels, num_classes)
    return model


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> Dict[str, float]:
    probs = torch.sigmoid(preds)
    preds_bin = (probs >= 0.5).float()

    intersection = (preds_bin * targets).sum(dim=(2, 3))
    union = (preds_bin + targets).clamp(0, 1).sum(dim=(2, 3))
    dice = (2 * intersection + eps) / (preds_bin.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + eps)
    iou = (intersection + eps) / (union + eps)

    tp = (preds_bin * targets).sum(dim=(2, 3))
    tn = ((1 - preds_bin) * (1 - targets)).sum(dim=(2, 3))
    fp = (preds_bin * (1 - targets)).sum(dim=(2, 3))
    fn = ((1 - preds_bin) * targets).sum(dim=(2, 3))
    pixel_acc = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "pixel_acc": pixel_acc.mean().item(),
    }


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    labels_file = Path(args.labels)
    split_file = Path(args.split_file)
    image_root = Path(args.image_root)
    checkpoint_path = Path(args.checkpoint)

    split_names = load_split_image_list(split_file, args.split)
    dataset = PlumeSegmentationDataset(
        labels_file=labels_file,
        image_root=image_root,
        image_names=split_names,
        img_size=args.img_size,
        augment=False,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_model(backbone=args.backbone, pretrained=not args.no_pretrained)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state.get("model_state", state))
    model.to(device)
    model.eval()

    total = 0
    metrics_sum = {"dice": 0.0, "iou": 0.0, "pixel_acc": 0.0}

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(images)["out"]
            batch_metrics = compute_metrics(outputs, masks, eps=args.eps)

            batch_size = images.size(0)
            total += batch_size
            for key in metrics_sum:
                metrics_sum[key] += batch_metrics[key] * batch_size

    if total == 0:
        print("No samples found for evaluation split.")
        return

    averaged = {key: metrics_sum[key] / total for key in metrics_sum}
    print(f"Results for split '{args.split}' ({total} samples):")
    for key, value in averaged.items():
        print(f"  {key}: {value:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained segmentation model.")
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
        help="Directory containing the image assets.",
    )
    parser.add_argument(
        "--checkpoint",
        default="data/models/segmentation/segmentation_best.pt",
        help="Checkpoint file produced by train_segmentation.py.",
    )
    parser.add_argument("--backbone", default="resnet50", help="Backbone name (resnet50, resnet101, mobilenet_v3).")
    parser.add_argument("--img-size", type=int, default=256, help="Image size used during training.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for evaluation.")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader workers.")
    parser.add_argument("--eps", type=float, default=1e-6, help="Numerical stability constant for metrics.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not load torchvision pretrained weights when building the model.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())


