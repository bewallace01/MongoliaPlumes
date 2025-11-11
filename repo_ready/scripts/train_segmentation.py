"""
Training script for plume segmentation using a DeepLabV3+ (ResNet101 backbone).

Features:
    * Loads the same Label Studio exports and train/val splits used for classification.
    * Supports joint image/mask augmentations and resizing.
    * Uses BCE + Dice loss for robust learning on imbalanced masks.
    * Tracks IoU, Dice, and pixel accuracy per epoch.
    * Saves the best model (highest validation IoU) to disk.

Example usage:
    python scripts/train_segmentation.py \
        --labels all_labels.json \
        --split-file train_test_split.json \
        --image-root labeling_data/media \
        --output-dir data/models/segmentation \
        --img-size 512 \
        --epochs 150 \
        --batch-size 2 \
        --amp
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda import amp
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F
from torchvision.transforms.functional import InterpolationMode
from torchvision import models as tv_models
from PIL import Image

from data_loader import load_split_image_list


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _normalize_image_name(image_name: str) -> str:
    name = Path(image_name).name
    if "-" in name:
        prefix, rest = name.split("-", 1)
        if rest.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")) and rest[:2].isdigit():
            return rest
    return name


def _extract_label_and_polygons(entry: dict) -> Tuple[int, List[dict]]:
    annotations = entry.get("annotations", [])
    if not annotations:
        return 0, []

    annotation = annotations[0]
    results = annotation.get("result", [])

    label = 0
    polygons: List[dict] = []
    for result in results:
        result_type = result.get("type")
        if result_type == "choices":
            choices = result.get("value", {}).get("choices", [])
            if "Has Plume" in choices:
                label = 1
            elif "No Plume" in choices:
                label = 0
        elif result_type in {"polygonlabels", "polygon"}:
            polygons.append(result)
    return label, polygons


def polygons_to_mask(
    polygons: List[dict],
    image_size: Tuple[int, int],
) -> np.ndarray:
    from PIL import ImageDraw

    width, height = image_size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for poly in polygons:
        value = poly.get("value", {})
        points = value.get("points", [])
        if not points:
            continue

        coords: List[Tuple[float, float]] = []
        for pt in points:
            if isinstance(pt, dict):
                x_pct = pt.get("x")
                y_pct = pt.get("y")
            else:
                x_pct, y_pct = pt
            x = float(x_pct) / 100.0 * width
            y = float(y_pct) / 100.0 * height
            coords.append((x, y))
        if coords:
            draw.polygon(coords, outline=1, fill=1)

    return np.array(mask, dtype=np.uint8)


class PlumeSegmentationDataset(Dataset):
    """
    Dataset for segmentation training. Returns (image_tensor, mask_tensor).
    """

    def __init__(
        self,
        labels_file: Path,
        image_root: Path,
        image_names: Iterable[str],
        img_size: int = 512,
        augment: bool = True,
    ) -> None:
        super().__init__()
        self.labels_path = labels_file
        self.image_root = image_root
        self.image_names = list(image_names)
        self.img_size = img_size
        self.augment = augment

        with self.labels_path.open("r") as f:
            self.entries = json.load(f)

        self.entry_map: Dict[str, dict] = {}
        for entry in self.entries:
            image_path = entry.get("data", {}).get("image", "")
            if not isinstance(image_path, str):
                continue
            normalized = _normalize_image_name(image_path)
            self.entry_map[normalized] = entry

        self.image_map: Dict[str, Path] = {}
        for path in self.image_root.glob("**/*"):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                continue
            normalized = _normalize_image_name(path.name)
            self.image_map[normalized] = path

        missing = [name for name in self.image_names if name not in self.image_map]
        if missing:
            raise FileNotFoundError(
                f"Unable to locate {len(missing)} images in '{self.image_root}'. Example: {missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        image_name = self.image_names[idx]
        entry = self.entry_map.get(image_name)
        if entry is None:
            raise KeyError(f"No label entry for '{image_name}'.")

        # Load image
        image_path = self.image_map[image_name]
        image = Image.open(image_path).convert("RGB")

        label, polygons = _extract_label_and_polygons(entry)
        if label == 1 and polygons:
            mask_np = polygons_to_mask(polygons, image.size)
        else:
            mask_np = np.zeros((image.height, image.width), dtype=np.uint8)
        mask = Image.fromarray(mask_np * 255, mode="L")

        image, mask = self.apply_transforms(image, mask, train=self.augment)

        return image, mask

    def apply_transforms(self, image: Image.Image, mask: Image.Image, train: bool):
        img_size = self.img_size

        # Resize (maintain aspect ratio via short side) then center crop
        size_tuple = (img_size, img_size)
        image = F.resize(image, size=size_tuple, interpolation=InterpolationMode.BILINEAR)
        mask = F.resize(mask, size=size_tuple, interpolation=InterpolationMode.NEAREST)

        if train:
            if random.random() < 0.5:
                image = F.hflip(image)
                mask = F.hflip(mask)
            if random.random() < 0.5:
                image = F.vflip(image)
                mask = F.vflip(mask)
            if random.random() < 0.3:
                angle = random.choice([-20, -10, 0, 10, 20])
                image = F.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
                mask = F.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
            if random.random() < 0.4:
                image = F.adjust_brightness(image, 0.9 + random.random() * 0.2)
                image = F.adjust_contrast(image, 0.9 + random.random() * 0.2)

        image = F.to_tensor(image)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std

        mask_tensor = torch.from_numpy(np.array(mask, dtype=np.float32) / 255.0).unsqueeze(0)

        return image, mask_tensor


def build_dataloaders(
    labels_file: Path,
    split_file: Path,
    image_root: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader]:
    train_names = load_split_image_list(split_file, "train")
    val_names = load_split_image_list(split_file, "validation")

    train_dataset = PlumeSegmentationDataset(
        labels_file=labels_file,
        image_root=image_root,
        image_names=train_names,
        img_size=img_size,
        augment=True,
    )
    val_dataset = PlumeSegmentationDataset(
        labels_file=labels_file,
        image_root=image_root,
        image_names=val_names,
        img_size=img_size,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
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
    return train_loader, val_loader


def build_model(backbone: str = "resnet101", num_classes: int = 1, pretrained: bool = True) -> nn.Module:
    backbone = backbone.lower()

    if backbone == "resnet50":
        pretrained_weights = (
            tv_models.segmentation.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        )
        backbone_weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        constructor = tv_models.segmentation.deeplabv3_resnet50
        classifier_in_channels = 2048
    elif backbone == "mobilenet_v3":
        pretrained_weights = (
            tv_models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        )
        backbone_weights = None  # handled internally
        constructor = tv_models.segmentation.deeplabv3_mobilenet_v3_large
        classifier_in_channels = 256
    else:  # default resnet101
        pretrained_weights = (
            tv_models.segmentation.DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        )
        backbone_weights = tv_models.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        constructor = tv_models.segmentation.deeplabv3_resnet101
        classifier_in_channels = 2048

    try:
        model = constructor(weights=pretrained_weights, weights_backbone=backbone_weights)
    except Exception as err:
        print(
            "Warning: failed to load pretrained weights "
            f"({err}); falling back to randomly initialized model."
        )
        model = constructor(weights=None, weights_backbone=None)

    model.classifier = tv_models.segmentation.deeplabv3.DeepLabHead(classifier_in_channels, num_classes)
    return model


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = torch.sigmoid(pred)
    numerator = 2 * (pred * target).sum(dim=(2, 3))
    denominator = (pred + target).sum(dim=(2, 3)) + eps
    dice = 1 - numerator / denominator
    return dice.mean()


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


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    labels_file = Path(args.labels)
    split_file = Path(args.split_file)
    image_root = Path(args.image_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_dataloaders(
        labels_file=labels_file,
        split_file=split_file,
        image_root=image_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model(
        backbone=args.backbone,
        num_classes=1,
        pretrained=not args.no_pretrained,
    ).to(device)
    criterion_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)
    scaler = amp.GradScaler(enabled=args.amp)

    best_iou = -math.inf
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_metrics_accum = {"dice": 0.0, "iou": 0.0, "pixel_acc": 0.0}

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad()
            with amp.autocast(enabled=args.amp):
                outputs = model(images)["out"]
                loss_bce = criterion_bce(outputs, masks)
                loss_dice = dice_loss(outputs, masks)
                loss = loss_bce + args.dice_lambda * loss_dice

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            batch_metrics = compute_metrics(outputs.detach(), masks)
            for key in train_metrics_accum:
                train_metrics_accum[key] += batch_metrics[key] * images.size(0)

        train_loss /= len(train_loader.dataset)
        for key in train_metrics_accum:
            train_metrics_accum[key] /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_metrics_accum = {"dice": 0.0, "iou": 0.0, "pixel_acc": 0.0}

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                outputs = model(images)["out"]
                loss_bce = criterion_bce(outputs, masks)
                loss_dice = dice_loss(outputs, masks)
                loss = loss_bce + args.dice_lambda * loss_dice

                val_loss += loss.item() * images.size(0)
                batch_metrics = compute_metrics(outputs, masks)
                for key in val_metrics_accum:
                    val_metrics_accum[key] += batch_metrics[key] * images.size(0)

        val_loss /= len(val_loader.dataset)
        for key in val_metrics_accum:
            val_metrics_accum[key] /= len(val_loader.dataset)

        scheduler.step()

        log_entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_iou": train_metrics_accum["iou"],
            "train_dice": train_metrics_accum["dice"],
            "train_pixel_acc": train_metrics_accum["pixel_acc"],
            "val_iou": val_metrics_accum["iou"],
            "val_dice": val_metrics_accum["dice"],
            "val_pixel_acc": val_metrics_accum["pixel_acc"],
        }
        history.append(log_entry)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val IoU: {val_metrics_accum['iou']:.4f} | Val Dice: {val_metrics_accum['dice']:.4f}"
        )

        if val_metrics_accum["iou"] > best_iou:
            best_iou = val_metrics_accum["iou"]
            best_path = output_dir / "segmentation_best.pt"
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_iou": best_iou}, best_path)
            print(f"  -> Saved new best model to {best_path} (IoU={best_iou:.4f})")

        history_path = output_dir / "training_history.json"
        with history_path.open("w") as f:
            json.dump(history, f, indent=2)

    print("Training complete.")
    print(f"Best validation IoU: {best_iou:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train plume segmentation model.")
    parser.add_argument("--labels", default="all_labels.json", help="Merged labels file.")
    parser.add_argument("--split-file", default="train_test_split.json", help="Train/val/test split file.")
    parser.add_argument("--image-root", default="labeling_data/media", help="Directory with plume images.")
    parser.add_argument("--output-dir", default="data/models/segmentation", help="Directory for outputs.")
    parser.add_argument("--img-size", type=int, default=512, help="Input size after resizing.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--amp", action="store_true", help="Use automatic mixed precision.")
    parser.add_argument("--pos-weight", type=float, default=5.0, help="Positive class weight for BCE loss.")
    parser.add_argument("--dice-lambda", type=float, default=1.0, help="Weight for dice loss.")
    parser.add_argument("--no-pretrained", action="store_true", help="Start from random weights instead of COCO pretrained.")
    parser.add_argument("--backbone", choices=["resnet101", "resnet50", "mobilenet_v3"], default="resnet101",
                        help="Base backbone architecture for DeepLabV3.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    train(args)

