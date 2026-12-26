"""Manifest-filtered VisA samples for category-specific PatchCore training and evaluation."""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

Sample = tuple[torch.Tensor, int, torch.Tensor]


def resize_geometry(
    width: int, height: int, resize: int, crop: int, *, letterbox: bool = False
) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """Return the resized image size and crop box, with negative offsets for padding."""
    scale = max(width, height) if letterbox else min(width, height)
    size = (max(1, width * resize // scale), max(1, height * resize // scale))
    if letterbox:
        left = -((crop - size[0]) // 2)
        top = -((crop - size[1]) // 2)
    else:
        left = round((size[0] - crop) / 2)
        top = round((size[1] - crop) / 2)
    return size, (left, top, left + crop, top + crop)


class VisaDataset(Dataset[Sample]):
    """Return (RGB [3,H,W], label 0/1, boolean mask [H,W]).

    Pass the official one-class CSV with split="train" or "test", or a single
    partition CSV (e.g. splits/val.csv) without a split argument. Root can be
    the raw VisA directory or the directory containing MVTec-style categories.
    RGB is ImageNet-normalized by default or in [0, 1] when normalize is false.
    """

    def __init__(
        self,
        root: Path,
        manifest: Path,
        category: str,
        *,
        split: str | None = None,
        resize: int = 256,
        crop: int = 224,
        letterbox: bool = False,
        square_resize: bool = False,
        normalize: bool = True,
    ) -> None:
        if not 0 < crop <= resize:
            raise ValueError("Expected 0 < crop <= resize")
        if letterbox and crop != resize:
            raise ValueError("The padded output side must equal the long-edge resize")
        if square_resize and (letterbox or crop != resize):
            raise ValueError("Square resize requires crop=resize and no letterboxing")
        self.resize = resize
        self.crop = crop
        self.letterbox = letterbox
        self.square_resize = square_resize
        self.normalize = normalize
        self.samples: list[tuple[Path, int, Path | None]] = []
        root = Path(root)
        prepared = root / "visa_pytorch"
        if not (prepared / category / "train").is_dir():
            prepared = root
        mvtec = (prepared / category / "train").is_dir()
        with Path(manifest).open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            official = "split" in (reader.fieldnames or ())
            if official and split not in ("train", "test"):
                raise ValueError("Choose train or test for the official manifest")
            if not official and split is not None:
                raise ValueError("The partition manifest already defines the split")
            for row in reader:
                if row["object" if official else "category"] != category:
                    continue
                if official and row["split"] != split:
                    continue
                if row["label"] not in ("normal", "anomaly"):
                    raise ValueError(f"Unexpected label {row['label']!r}")
                label = int(row["label"] == "anomaly")
                if label and not row["mask"]:
                    raise ValueError(f"Missing mask for {row['image']}")
                image = root / row["image"]
                mask = root / row["mask"] if label else None
                if mvtec:
                    folder = prepared / category
                    image = (
                        folder
                        / row.get("split", "test")
                        / ("bad" if label else "good")
                        / image.name
                    )
                    if mask is not None:
                        mask = folder / "ground_truth" / "bad" / mask.name
                self.samples.append((image, label, mask))
        if not self.samples:
            raise ValueError(f"No samples for {category!r} in {manifest}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        path, label, mask_path = self.samples[index]
        with Image.open(path) as source:
            width, height = source.size
            if self.square_resize:
                size, box = (self.resize, self.resize), (0, 0, self.crop, self.crop)
            else:
                size, box = resize_geometry(
                    width, height, self.resize, self.crop, letterbox=self.letterbox
                )
            rgb = source.convert("RGB").resize(size, Image.Resampling.BILINEAR)
            if not self.letterbox:
                rgb = rgb.crop(box)
        image = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        image = (
            image.reshape(rgb.height, rgb.width, 3).permute(2, 0, 1).float().div_(255)
        )
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        if self.normalize:
            image = (image - mean) / std
        if self.letterbox:
            left, top, right, bottom = box
            padding = (-left, right - rgb.width, -top, bottom - rgb.height)
            if self.normalize:
                image = F.pad(image, padding)
            else:
                image = F.pad(image - mean, padding) + mean
        mask = torch.zeros((self.crop, self.crop), dtype=torch.bool)
        if mask_path is not None:
            with Image.open(mask_path) as annotation:
                if annotation.size != (width, height):
                    raise ValueError(f"Image and mask sizes differ for {path}")
                binary = (
                    annotation.convert("L")
                    .resize(size, Image.Resampling.NEAREST)
                    .crop(box)
                )
            mask = (
                torch.frombuffer(bytearray(binary.tobytes()), dtype=torch.uint8)
                .reshape_as(mask)
                .ne(0)
            )
        return image, label, mask
