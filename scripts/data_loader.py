"""
Utilities for loading plume classification/segmentation data from Label Studio exports.

This module provides:

* Functions to load the train/val/test splits produced by ``split_labels.py``.
* A ``PlumeDataset`` PyTorch dataset that yields image tensors, binary labels,
  and optional segmentation masks.
* Helper utilities for converting Label Studio polygon annotations into binary
  masks and for resolving image file paths.

Example
-------

>>> from torchvision import transforms
>>> from data_loader import PlumeDataset, load_split_image_list
>>> image_root = "../labeling_data/media"
>>> labels_file = "../all_labels.json"
>>> split_file = "../train_test_split.json"
>>> train_names = load_split_image_list(split_file, split="train")
>>> dataset = PlumeDataset(
...     labels_file=labels_file,
...     image_root=image_root,
...     image_names=train_names,
...     include_masks=True,
...     transforms=transforms.ToTensor(),
... )
>>> img, target = dataset[0]
>>> img.shape  # C x H x W

The dataset returns ``(image_tensor, target_dict)`` where ``target_dict`` always
contains ``"label"`` (0/1). If ``include_masks`` is ``True`` and the sample has
polygon annotations, ``target_dict`` also includes a ``"mask"`` tensor.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as F
from torchvision.transforms.functional import InterpolationMode


def load_split_image_list(split_file: str | Path, split: str) -> List[str]:
    """
    Load the image list for a given split from ``train_test_split.json``.

    Parameters
    ----------
    split_file:
        Path to the JSON split file.
    split:
        One of ``"train"``, ``"validation"``, or ``"test"``.

    Returns
    -------
    list of str
        Image filenames (without UUID prefixes) belonging to the requested split.
    """
    split_path = Path(split_file)
    with split_path.open("r") as f:
        split_data = json.load(f)

    split_key = {"train": "train", "val": "validation", "valid": "validation", "validation": "validation",
                 "test": "test", "trainval": None}.get(split.lower())
    if split_key is None:
        raise ValueError(f"Invalid split '{split}'. Choose from 'train', 'validation', or 'test'.")

    image_names = split_data[split_key]["images"]
    return image_names


def _normalize_image_name(image_name: str) -> str:
    """
    Remove UUID prefixes from image filenames exported by Label Studio.

    Example: ``"bde5f767-20241113_AOI_crop.png" -> "20241113_AOI_crop.png"``
    """
    name = Path(image_name).name
    if "-" in name:
        prefix, rest = name.split("-", 1)
        if rest.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")) and rest[:2].isdigit():
            return rest
    return name


def _build_image_map(image_root: Path) -> Dict[str, Path]:
    """
    Build a mapping from normalized image names to actual file paths within ``image_root``.
    """
    image_map: Dict[str, Path] = {}
    if not image_root.exists():
        raise FileNotFoundError(f"Image root directory '{image_root}' does not exist.")

    for path in image_root.glob("**/*"):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            continue
        normalized = _normalize_image_name(path.name)
        image_map[normalized] = path
    return image_map


def _extract_label_and_polygons(label_entry: dict) -> Tuple[int, List[dict]]:
    """
    Extract the binary class label (0/1) and polygon annotations (if any) from
    a Label Studio task entry.

    Returns
    -------
    label : int
        1 for "Has Plume", 0 otherwise.
    polygons : list of dict
        Polygon annotation dictionaries (Label Studio format) associated with the task.
    """
    annotations = label_entry.get("annotations", [])
    if not annotations:
        return 0, []

    annotation = annotations[0]  # assume single annotator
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


def _polygon_to_mask(
    polygons: List[dict],
    image_size: Tuple[int, int],
) -> np.ndarray:
    """
    Convert Label Studio polygon annotations into a binary mask.

    Parameters
    ----------
    polygons:
        List of Label Studio polygon dictionaries.
    image_size:
        (width, height) of the target image.

    Returns
    -------
    mask : np.ndarray
        Binary mask of shape (height, width) with dtype np.uint8.
    """
    width, height = image_size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for poly in polygons:
        value = poly.get("value", {})
        points = value.get("points", [])
        if not points:
            continue

        # Points may be stored as list of [x%, y%] or dicts; handle both.
        xy: List[Tuple[float, float]] = []
        for pt in points:
            if isinstance(pt, dict):
                x_pct = pt.get("x")
                y_pct = pt.get("y")
            else:
                x_pct, y_pct = pt
            x = float(x_pct) / 100.0 * width
            y = float(y_pct) / 100.0 * height
            xy.append((x, y))

        if xy:
            draw.polygon(xy, outline=1, fill=1)

    return np.array(mask, dtype=np.uint8)


class PlumeDataset(Dataset):
    """
    PyTorch dataset yielding (image, target) pairs for plume classification/segmentation.

    Parameters
    ----------
    labels_file:
        Path to ``all_labels.json`` (merged Label Studio export).
    image_root:
        Directory containing the actual image files.
    image_names:
        Iterable of image filenames (normalized, without UUID prefixes) that define the dataset.
    include_masks:
        If ``True``, include segmentation masks (when available) in the target dictionary.
    transforms:
        Callable applied to the PIL image before returning (e.g. torchvision transforms).
    target_transforms:
        Optional transform applied to the target dictionary (after masks are added).
    """

    def __init__(
        self,
        labels_file: str | Path,
        image_root: str | Path,
        image_names: Iterable[str],
        include_masks: bool = True,
        transforms=None,
        target_transforms=None,
    ) -> None:
        super().__init__()
        self.labels_path = Path(labels_file)
        self.image_root = Path(image_root)
        self.include_masks = include_masks
        self.transforms = transforms
        self.target_transforms = target_transforms

        with self.labels_path.open("r") as f:
            self.label_entries = json.load(f)

        # Map normalized name -> label entry
        self.label_map: Dict[str, dict] = {}
        for entry in self.label_entries:
            image_path = entry.get("data", {}).get("image", "")
            if not isinstance(image_path, str):
                continue
            normalized = _normalize_image_name(image_path)
            self.label_map[normalized] = entry

        self.image_names = list(image_names)
        self.image_map = _build_image_map(self.image_root)

        missing = [name for name in self.image_names if name not in self.image_map]
        if missing:
            raise FileNotFoundError(
                f"Unable to find {len(missing)} images in '{self.image_root}'. "
                f"First missing example: {missing[0]}"
            )

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.image_names)

    def get_label_for_image(self, image_name: str) -> int:
        """
        Return the binary label (0/1) for the given normalized image name.
        """
        entry = self.label_map.get(image_name)
        if entry is None:
            raise KeyError(f"No label entry found for image '{image_name}'.")
        label, _ = _extract_label_and_polygons(entry)
        return label

    def __getitem__(self, idx: int):  # type: ignore[override]
        image_name = self.image_names[idx]
        image_path = self.image_map[image_name]

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Load label information
        label_entry = self.label_map.get(image_name)
        if label_entry is None:
            raise KeyError(f"No label entry found for image '{image_name}'.")

        label, polygons = _extract_label_and_polygons(label_entry)

        target = {"label": torch.tensor(label, dtype=torch.float32)}

        if self.include_masks and label and polygons:
            mask_np = _polygon_to_mask(polygons, image.size)
            mask_tensor = torch.from_numpy(mask_np.astype(np.float32))
            target["mask"] = mask_tensor

        if self.transforms:
            image = self.transforms(image)

        if self.target_transforms:
            target = self.target_transforms(target)

        return image, target


class PlumeSegmentationDataset(Dataset):
    """
    Dataset returning (image_tensor, mask_tensor, label) pairs for segmentation training/evaluation.
    """

    def __init__(
        self,
        labels_file: str | Path,
        image_root: str | Path,
        image_names: Iterable[str],
        img_size: int = 512,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.labels_path = Path(labels_file)
        self.image_root = Path(image_root)
        self.image_names = list(image_names)
        self.img_size = img_size
        self.augment = augment

        with self.labels_path.open("r") as f:
            self.label_entries = json.load(f)

        self.entry_map: Dict[str, dict] = {}
        for entry in self.label_entries:
            image_path = entry.get("data", {}).get("image", "")
            if not isinstance(image_path, str):
                continue
            normalized = _normalize_image_name(image_path)
            self.entry_map[normalized] = entry

        self.image_map = _build_image_map(self.image_root)
        missing = [name for name in self.image_names if name not in self.image_map]
        if missing:
            raise FileNotFoundError(
                f"Unable to locate {len(missing)} images in '{self.image_root}'. "
                f"First missing example: {missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        image_name = self.image_names[idx]
        entry = self.entry_map.get(image_name)
        if entry is None:
            raise KeyError(f"No label entry for '{image_name}'.")

        image_path = self.image_map[image_name]
        image = Image.open(image_path).convert("RGB")

        label, polygons = _extract_label_and_polygons(entry)
        if label == 1 and polygons:
            mask_np = _polygon_to_mask(polygons, image.size)
        else:
            mask_np = np.zeros((image.height, image.width), dtype=np.uint8)
        mask = Image.fromarray(mask_np * 255, mode="L")

        image, mask = self._apply_transforms(image, mask, train=self.augment)
        return image, mask

    def _apply_transforms(self, image: Image.Image, mask: Image.Image, train: bool):
        size_tuple = (self.img_size, self.img_size)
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


__all__ = [
    "PlumeDataset",
    "PlumeSegmentationDataset",
    "load_split_image_list",
]


if __name__ == "__main__":
    # Simple smoke test to ensure dataset wiring works.
    import argparse

    from torchvision import transforms

    parser = argparse.ArgumentParser(description="Quick inspection of the PlumeDataset.")
    parser.add_argument("--labels", default="all_labels.json", help="Path to merged labels file.")
    parser.add_argument("--split-file", default="train_test_split.json", help="Path to split file.")
    parser.add_argument("--split", default="train", help="Split to inspect: train/validation/test.")
    parser.add_argument("--image-root", default="labeling_data/media", help="Directory with images.")
    parser.add_argument("--with-masks", action="store_true", help="Include segmentation masks.")
    args = parser.parse_args()

    image_names = load_split_image_list(args.split_file, args.split)
    dataset = PlumeDataset(
        labels_file=args.labels,
        image_root=args.image_root,
        image_names=image_names,
        include_masks=args.with_masks,
        transforms=transforms.ToTensor(),
    )
    print(f"Loaded {len(dataset)} samples for split '{args.split}'.")
    image, target = dataset[0]
    print("Image tensor shape:", image.shape)
    print("Target keys:", target.keys())

