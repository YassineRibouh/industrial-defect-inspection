"""Train EfficientAD-S on one VisA product and score its frozen validation rows."""

import argparse
import csv
import json
import time
from collections import deque
from hashlib import sha256
from itertools import chain
from pathlib import Path
from statistics import mean
from uuid import uuid4

import anomalib
import torch
import yaml
from anomalib.data import ImageBatch, ImageItem
from anomalib.models import EfficientAd
from anomalib.models.image.efficient_ad.torch_model import (
    AutoEncoder,
    imagenet_norm_batch,
)
from lightning import Callback, LightningDataModule, Trainer, seed_everything
from torch.utils.data import DataLoader, Dataset, random_split
from validation_operating_points import operating_point, read

from defect_inspect.data import VisaDataset
from defect_inspect.efficientad import DECAY_FRACTION, efficientad_lr_schedule
from defect_inspect.metrics import validation_metrics
from defect_inspect.scoring import configure_fp32, precision_settings

ROOT = Path("data/visa")
CACHE = Path("data/weights-cache")
VAL_MANIFEST = Path("splits/val.csv")
DEFAULT_INPUT_CONFIG = Path("configs/m3_input.yaml")
GEOMETRY_KEYS = ("resize", "crop", "letterbox", "square_resize")
CALIBRATION_FRACTION = 0.1
CALIBRATION_SEED = 42


class ManifestImages(Dataset):
    """Adapt shared VisA crops and masks to the anomalib batch format."""

    def __init__(self, images: VisaDataset, rows: list[dict[str, str]]) -> None:
        if len(images) != len(rows):
            raise ValueError("Dataset length differs from its manifest")
        self.images = images
        self.rows = rows

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> ImageItem:
        path = self.rows[index]["image"]
        image, label, mask = self.images[index]
        if Path(path).name != self.images.samples[index][0].name or label != int(
            self.rows[index]["label"] == "anomaly"
        ):
            raise ValueError(f"Dataset sample differs from manifest row {path}")
        return ImageItem(image=image, image_path=path, gt_label=label, gt_mask=mask)


class ProductData(LightningDataModule):
    """Provide the batch-size-one fit loader EfficientAD expects."""

    train_batch_size = 1

    def __init__(
        self, train: Dataset, calibration: Dataset, val: ManifestImages
    ) -> None:
        super().__init__()
        self.train = train
        self.calibration = calibration
        self.val = val

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train,
            batch_size=self.train_batch_size,
            shuffle=True,
            collate_fn=ImageBatch.collate,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val, batch_size=4, collate_fn=ImageBatch.collate)

    def calibration_dataloader(self) -> DataLoader:
        return DataLoader(self.calibration, batch_size=4, collate_fn=ImageBatch.collate)


class CropAwareAutoEncoder(torch.nn.Module):
    """Pad the encoder input while decoding on the unpadded crop grid."""

    def __init__(self, original: AutoEncoder, crop: int) -> None:
        super().__init__()
        border = 256 - crop
        before = border // 2
        after = border - before
        self.input_padding = torch.nn.ReplicationPad2d((before, after, before, after))
        self.encoder = original.encoder
        self.decoder = original.decoder

    def forward(self, image: torch.Tensor, image_size: torch.Size) -> torch.Tensor:
        return self.decoder(
            self.encoder(self.input_padding(imagenet_norm_batch(image))), image_size
        )


class LocalEfficientAd(EfficientAd):
    """Load the verified teacher without using the system model cache."""

    def __init__(
        self,
        teacher_weights: Path,
        imagenette: Path,
        crop: int,
        *,
        run_config: dict | None = None,
    ) -> None:
        super().__init__(
            imagenet_dir=imagenette,
            model_size="small",
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )
        self.teacher_weights = teacher_weights
        self.run_config = run_config or {}
        if crop < 256:
            self.model.ae = CropAwareAutoEncoder(self.model.ae, crop)

    def prepare_pretrained_model(self) -> None:
        self.model.teacher.load_state_dict(
            torch.load(
                self.teacher_weights, map_location=self.device, weights_only=True
            )
        )

    def configure_optimizers(self) -> dict[str, object]:
        optimizer = torch.optim.Adam(
            chain(self.model.student.parameters(), self.model.ae.parameters()),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": efficientad_lr_schedule(
                optimizer, self.run_config.get("max_steps", self.trainer.max_steps)
            ),
        }

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        super().on_save_checkpoint(checkpoint)
        checkpoint["efficientad_config"] = self.run_config


class SaveTrainingState(Callback):
    """Write the latest full checkpoint after an optimizer step completes."""

    def __init__(self, path: Path, every: int) -> None:
        self.path = path
        self.every = every

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == trainer.max_steps or step % self.every == 0:
            trainer.save_checkpoint(self.path)


class FitProgress(Callback):
    """Emit periodic progress to the run log."""

    def __init__(self) -> None:
        self.recent_losses: deque[float] = deque(maxlen=100)
        self.previous_lr: float | None = None

    def on_train_start(self, trainer, pl_module) -> None:
        self.previous_lr = float(trainer.optimizers[0].param_groups[0]["lr"])
        if trainer.global_step:
            print(
                f"Restored optimizer step {trainer.global_step}, "
                f"next_lr={self.previous_lr:.2e}",
                flush=True,
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        loss = outputs["loss"].item()
        self.recent_losses.append(loss)
        lr = float(trainer.optimizers[0].param_groups[0]["lr"])
        if self.previous_lr is not None and lr != self.previous_lr:
            print(
                f"LR changed after optimizer step {step}: "
                f"{self.previous_lr:.2e} -> {lr:.2e}",
                flush=True,
            )
        self.previous_lr = lr
        if step in (1, 100, trainer.max_steps) or step % 250 == 0:
            print(
                f"Training step {step}/{trainer.max_steps}: loss={loss:.6f}, "
                f"mean_recent_loss={mean(self.recent_losses):.6f}, next_lr={lr:.2e}",
                flush=True,
            )


@torch.inference_mode()
def score_validation(model, data: ProductData) -> tuple[list[dict], dict]:
    """Calibrate on reserved training normals, then score every validation row."""
    loader = data.val_dataloader()
    model.to("cuda").eval()
    model.model.quantiles.update(
        model.map_norm_quantiles(data.calibration_dataloader())
    )
    scores, maps, labels, masks, paths = [], [], [], [], []
    for batch in loader:
        prediction = model.model(batch.image.to(model.device))
        scores.append(prediction.pred_score.reshape(-1).cpu())
        maps.append(prediction.anomaly_map[:, 0].cpu())
        labels.append(batch.gt_label)
        masks.append(batch.gt_mask)
        paths.extend(batch.image_path)
    if paths != [row["image"] for row in data.val.rows]:
        raise ValueError("Validation predictions do not match the frozen manifest")
    image_scores = torch.cat(scores)
    metrics = validation_metrics(
        torch.cat(labels), image_scores, torch.cat(masks), torch.cat(maps)
    )
    rows = [
        dict(
            category=row["category"],
            image=row["image"],
            label=row["label"],
            score=score,
        )
        for row, score in zip(data.val.rows, image_scores.tolist(), strict=True)
    ]
    full_recall = operating_point(rows, "score")
    return rows, {
        **full_recall,
        **metrics,
        "allow_one_miss": (
            operating_point(rows, "score", allowed_misses=1)
            if full_recall["defects"] > 1
            else None
        ),
    }


def main() -> None:
    """Fit one seeded EfficientAD-S model and save its weights and val results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int, help="Total schedule across sessions.")
    parser.add_argument("--input-config", type=Path)
    parser.add_argument("--imagenette-train", type=Path)
    parser.add_argument("--resume-from", type=Path, help="A full resume.ckpt file.")
    parser.add_argument(
        "--stop-at-step", type=int, help="Absolute optimizer step to stop this session."
    )
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    args = parser.parse_args()
    previous_config = {}
    starting_step = 0
    if args.resume_from is not None:
        checkpoint = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        previous_config = checkpoint.get("efficientad_config", {})
        starting_step = checkpoint.get("global_step", 0)
        if not (
            previous_config
            and starting_step > 0
            and checkpoint.get("optimizer_states")
            and checkpoint.get("lr_schedulers")
        ):
            parser.error("--resume-from needs a full EfficientAD runner checkpoint")
        del checkpoint

    category = args.category or previous_config.get("category", "pcb1")
    seed = args.seed if args.seed is not None else previous_config.get("seed", 0)
    if args.max_steps is None:
        args.max_steps = previous_config.get("max_steps", 5000)
    if args.max_steps < 2:
        parser.error("--max-steps must be at least 2")
    stop_at = args.stop_at_step if args.stop_at_step is not None else args.max_steps
    if not starting_step < stop_at <= args.max_steps:
        parser.error(
            "Stopping step must be above the starting step and within the budget"
        )
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")

    imagenette = args.imagenette_train or Path(
        previous_config.get("imagenette", CACHE / "imagenette2/train")
    )
    teacher = CACHE / "efficientad_pretrained_weights/pretrained_teacher_small.pth"
    if not teacher.is_file() or not imagenette.is_dir():
        parser.error(f"Expected {teacher} and the ImageFolder directory {imagenette}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this run")

    if args.input_config is None and previous_config:
        geometry = {key: previous_config[key] for key in GEOMETRY_KEYS}
    else:
        path = args.input_config or DEFAULT_INPUT_CONFIG
        geometry = yaml.safe_load(path.read_text(encoding="utf-8"))
    geometry.setdefault("letterbox", False)
    geometry.setdefault("square_resize", False)
    official = ROOT / "split_csv/1cls.csv"
    config = dict(
        category=category,
        model_size="small",
        seed=seed,
        max_steps=args.max_steps,
        lr_decay_fraction=DECAY_FRACTION,
        lr_decay_step=int(DECAY_FRACTION * args.max_steps),
        lr_scheduler_interval="step",
        calibration_fraction=CALIBRATION_FRACTION,
        calibration_seed=CALIBRATION_SEED,
        imagenette=str(imagenette),
        teacher_sha256=sha256(teacher.read_bytes()).hexdigest(),
        train_manifest_sha256=sha256(official.read_bytes()).hexdigest(),
        val_manifest_sha256=sha256(VAL_MANIFEST.read_bytes()).hexdigest(),
        ae_encoder_input_side=max(256, geometry["crop"]),
        ae_encoder_padding="replicate" if geometry["crop"] < 256 else "none",
        **geometry,
    )
    if previous_config and config != previous_config:
        changed = [
            key
            for key in sorted(config.keys() | previous_config.keys())
            if config.get(key) != previous_config.get(key)
        ]
        parser.error(
            f"Resume settings differ from the checkpoint: {', '.join(changed)}"
        )

    training = [
        row
        for row in read(official)
        if row["object"] == category and row["split"] == "train"
    ]
    validation = [row for row in read(VAL_MANIFEST) if row["category"] == category]
    if len(training) < 2 or any(row["label"] != "normal" for row in training):
        raise ValueError("Expected at least two official training normals")
    if {row["label"] for row in validation} != {"normal", "anomaly"}:
        raise ValueError("Expected both classes in the frozen validation split")

    normals = ManifestImages(
        VisaDataset(
            ROOT, official, category, split="train", normalize=False, **geometry
        ),
        training,
    )
    calibration_count = max(1, int(CALIBRATION_FRACTION * len(normals)))
    fit, calibration = random_split(
        normals,
        [len(normals) - calibration_count, calibration_count],
        generator=torch.Generator().manual_seed(CALIBRATION_SEED),
    )
    data = ProductData(
        fit,
        calibration,
        ManifestImages(
            VisaDataset(ROOT, VAL_MANIFEST, category, normalize=False, **geometry),
            validation,
        ),
    )
    seed_everything(seed, workers=True)
    torch.set_num_threads(4)
    model = LocalEfficientAd(teacher, imagenette, geometry["crop"], run_config=config)
    run_id = f"{category}_seed{seed}_steps{stop_at}_{uuid4().hex[:8]}"
    model_dir = Path("models/efficientad") / run_id
    model_dir.mkdir(parents=True)
    resume_path = model_dir / "resume.ckpt"
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        max_steps=stop_at,
        max_epochs=-1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_checkpointing=False,
        logger=False,
        callbacks=[
            FitProgress(),
            SaveTrainingState(resume_path, args.checkpoint_every),
        ],
        default_root_dir=model_dir,
    )
    print(
        f"{run_id}: {len(fit)} training normals, {len(calibration)} reserved calibration "
        f"normals, {len(validation)} validation images. "
        f"Session ends at {stop_at}/{args.max_steps}; checkpoint {resume_path}",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.fit(model, datamodule=data, ckpt_path=args.resume_from)
    if trainer.global_step != stop_at or not resume_path.is_file():
        raise RuntimeError("Training did not reach the requested checkpoint")
    scheduler_step = trainer.lr_scheduler_configs[0].scheduler.last_epoch
    if scheduler_step != trainer.global_step:
        raise RuntimeError(
            "Learning-rate scheduler is out of sync with optimizer steps"
        )
    learning_rate = float(trainer.optimizers[0].param_groups[0]["lr"])
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - start
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved_mib = torch.cuda.max_memory_reserved() / 2**20
    print(
        f"Fit complete in {fit_seconds:.1f} s, {peak_mib:.1f} MiB peak allocated",
        flush=True,
    )

    configure_fp32()
    scores, metrics = score_validation(model, data)
    model_path = model_dir / "efficientad.pt"
    torch.save({"config": config, "state": model.model.cpu().state_dict()}, model_path)
    output = Path("results/efficientad")
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{run_id}_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    report = dict(
        **precision_settings(),
        config=config,
        run_id=run_id,
        split="val",
        model=str(model_path),
        resume_checkpoint=str(resume_path),
        resumed_from=str(args.resume_from) if args.resume_from else None,
        starting_step=starting_step,
        completed_steps=trainer.global_step,
        scheduler_step=scheduler_step,
        next_learning_rate=learning_rate,
        anomalib_version=anomalib.__version__,
        torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        train_images=len(fit),
        calibration_images=len(calibration),
        validation_images=len(validation),
        fit_seconds=fit_seconds,
        peak_cuda_allocated_mib=peak_mib,
        peak_cuda_reserved_mib=peak_reserved_mib,
        **metrics,
    )
    target = output / f"{run_id}.json"
    target.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(target, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
