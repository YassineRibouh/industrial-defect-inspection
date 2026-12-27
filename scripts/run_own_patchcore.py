"""Fit the custom WideResNet PatchCore on training normals and score validation."""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from defect_inspect.data import VisaDataset
from defect_inspect.metrics import validation_metrics
from defect_inspect.patchcore import FeatureExtractor, score_patches, select_coreset
from defect_inspect.scoring import configure_fp32, record_precision


@torch.no_grad()
def training_descriptors(
    train: VisaDataset,
    extractor: FeatureExtractor,
    device: torch.device,
    *,
    storage: Path | None = None,
) -> torch.Tensor:
    """Collect ordered training patches in host RAM or a temporary mapped file."""
    patches: torch.Tensor | None = None
    offset = 0
    print(
        f"Extracting descriptors from {len(train)} normal training images", flush=True
    )
    for images, labels, _ in DataLoader(train, batch_size=4):
        if labels.any():
            raise ValueError("Training manifest contains an anomaly")
        features = extractor(images.to(device)).flatten(2).transpose(1, 2)
        if patches is None:
            shape = (len(train), features.shape[1], features.shape[2])
            if storage is None:
                patches = torch.empty(shape, dtype=torch.float32)
            else:
                patches = torch.from_file(
                    str(storage),
                    shared=True,
                    size=shape[0] * shape[1] * shape[2],
                    dtype=torch.float32,
                ).view(shape)
        patches[offset : offset + len(images)].copy_(features)
        offset += len(images)
    if patches is None:
        raise ValueError("Training data is empty")
    return patches.flatten(0, 1)


@torch.no_grad()
def main() -> None:
    """Fit the custom WideResNet PatchCore on training normals and score validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="pcb1")
    parser.add_argument(
        "--scores-dir", type=Path, help="Save per-image validation scores here."
    )
    parser.add_argument(
        "--save-dir", type=Path, help="Save a fresh bank and matching backbone for export."
    )
    args = parser.parse_args()
    if args.save_dir is not None and args.save_dir.exists():
        parser.error("--save-dir must be a new directory")
    root = Path("data/visa")
    train = VisaDataset(root, root / "split_csv/1cls.csv", args.category, split="train")
    val = VisaDataset(root, Path("splits/val.csv"), args.category)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_fp32()
    torch.set_num_threads(4)
    extractor = FeatureExtractor().to(device)
    flat = training_descriptors(train, extractor, device)
    print(f"Selecting the 1% coreset from {len(flat):,} descriptors", flush=True)
    bank = select_coreset(flat, max(1, len(flat) // 100), selection_device=device).to(
        device
    )
    del flat
    if args.save_dir is not None:
        from safetensors.torch import save_file

        args.save_dir.mkdir(parents=True)
        torch.save(
            {
                "category": args.category,
                "geometry": {"resize": 256, "crop": 224, "letterbox": False},
                "counts": {1: len(bank)},
                "bank": bank.cpu(),
                "seed": 42,
            },
            args.save_dir / "bank.pt",
        )
        save_file(
            {k: v.cpu().contiguous() for k, v in extractor.backbone.state_dict().items()},
            str(args.save_dir / "backbone.safetensors"),
        )
    scores, heatmaps, targets, masks = [], [], [], []
    print(f"Scoring {len(val)} validation images", flush=True)
    for images, labels, mask in DataLoader(val, batch_size=4):
        features = extractor(images.to(device))
        score, heat = score_patches(
            features, bank, (images.shape[-2], images.shape[-1])
        )
        scores.append(score.cpu())
        heatmaps.append(heat[:, 0].cpu())
        targets.append(labels)
        masks.append(mask)
    metrics = validation_metrics(
        torch.cat(targets), torch.cat(scores), torch.cat(masks), torch.cat(heatmaps)
    )
    row = dict(
        category=args.category,
        split="val",
        backbone="wide_resnet50_2",
        crop=224,
        resize=256,
        coreset_ratio=0.01,
        seed=42,
        train_images=len(train),
        validation_images=len(val),
        **metrics,
    )
    if args.scores_dir is not None:
        with Path("splits/val.csv").open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["category"] == args.category]
        args.scores_dir.mkdir(parents=True, exist_ok=True)
        target = args.scores_dir / f"{args.category}.csv"
        pending = target.with_suffix(".tmp")
        with pending.open("w", newline="") as stream:
            output = csv.writer(stream, lineterminator="\n")
            output.writerow(("category", "image", "label", "score"))
            for sample, entry, label, score in zip(
                val.samples,
                rows,
                torch.cat(targets).tolist(),
                torch.cat(scores).tolist(),
                strict=True,
            ):
                if sample[0].name != Path(entry["image"]).name or label != int(
                    entry["label"] == "anomaly"
                ):
                    raise ValueError("Validation predictions do not match the manifest")
                output.writerow((args.category, entry["image"], entry["label"], score))
        pending.replace(target)
    output = args.save_dir if args.save_dir is not None else Path("results")
    dest = output / f"own_patchcore_{args.category}_val.csv"
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(row)
    record_precision(dest.with_suffix(".json"))


if __name__ == "__main__":
    main()
