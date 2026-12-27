"""Export and verify own PatchCore 1% in FP32, one category at a time."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort

if __package__:
    from .cpu_runtime import configure_cpu, session_options
else:
    from cpu_runtime import configure_cpu, session_options
import torch
from onnx import numpy_helper
from safetensors.torch import load_file
from torch import Tensor, nn

from defect_inspect.data import VisaDataset
from defect_inspect.patchcore import FeatureExtractor, score_patch_grid, score_patches
from defect_inspect.scoring import precision_settings

ROOT = Path(__file__).resolve().parents[1]
CROP = 224
RESIZE = 256
OPSET = 18
MAX_ERROR = 1e-4  # Historical absolute gate only
RELATIVE_LIMIT = 1e-5
ParitySample = tuple[str, VisaDataset, int]


class PatchCoreExport(nn.Module):
    """Keep the original FP32 scoring path and its bank in the export graph."""

    def __init__(self, extractor: nn.Module, bank: Tensor) -> None:
        super().__init__()
        self.extractor = extractor
        self.register_buffer("bank", bank)
        self.register_buffer("center", bank.mean(dim=0))

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        descriptors = self.extractor(image)
        batch, channels, height, width = descriptors.shape
        queries = descriptors.permute(0, 2, 3, 1).reshape(-1, channels)
        # A common translation reduces cancellation in cdist. Search every
        # bank vector, then measure the winning distance by direct subtraction.
        centered_bank = self.bank - self.center
        nearest = []
        for start in range(0, len(queries), 512):
            query = queries[start : start + 512]
            centered_query = query - self.center
            best = query.new_full((len(query),), float("inf"))
            best_index = torch.zeros_like(best, dtype=torch.long)
            for offset in range(0, len(self.bank), 4096):
                chunk = centered_bank[offset : offset + 4096]
                distance, index = torch.cdist(centered_query, chunk).min(dim=1)
                best_index = torch.where(distance < best, index + offset, best_index)
                best = torch.minimum(best, distance)
            nearest.append(
                torch.linalg.vector_norm(query - self.bank[best_index], dim=1)
            )
        grid = torch.cat(nearest).reshape(batch, 1, height, width)
        return score_patch_grid(grid, (CROP, CROP))


def validate_graph(path: Path, bank: Tensor) -> None:
    onnx.checker.check_model(str(path))
    graph = onnx.load(path, load_external_data=False)
    if any(
        onnx.external_data_helper.uses_external_data(t) for t in graph.graph.initializer
    ):
        raise ValueError("Expected a self-contained ONNX graph")
    embedded = next(
        (tensor for tensor in graph.graph.initializer if tensor.name == "bank"), None
    )
    if embedded is None or not np.array_equal(
        numpy_helper.to_array(embedded), bank.numpy()
    ):
        raise ValueError("ONNX bank does not match the saved FP32 coreset")
    if not any(node.op_type == "MatMul" for node in graph.graph.node):
        raise ValueError("Expected exact distance computation inside the ONNX graph")


@torch.no_grad()
def export_graph(model: PatchCoreExport, example: Tensor, path: Path) -> None:
    torch.onnx.export(
        model,
        (example,),
        str(path),
        dynamo=True,
        opset_version=OPSET,
        optimize=False,
        external_data=False,
        input_names=["image"],
        output_names=["score", "heatmap"],
        verbose=False,
    )
    validate_graph(path, model.bank)


def max_error(reference: Tensor, exported: np.ndarray) -> float:
    if reference.shape != exported.shape:
        raise ValueError(f"Output shapes differ: {reference.shape} vs {exported.shape}")
    expected = reference.numpy()
    if not np.isfinite(expected).all() or not np.isfinite(exported).all():
        raise ValueError("Nonfinite parity output")
    return float(np.max(np.abs(expected - exported)))


@torch.no_grad()
def compare(
    model: PatchCoreExport, session: ort.InferenceSession, samples: list[ParitySample]
) -> list[dict]:
    rows = []
    for partition, dataset, index in samples:
        image, label, _ = dataset[index]
        # Match the contiguous NCHW batches in the original validation DataLoader.
        batch = image.unsqueeze(0).contiguous()
        score, heatmap = score_patches(model.extractor(batch), model.bank, (CROP, CROP))
        onnx_score, onnx_heatmap = session.run(
            ["score", "heatmap"], {"image": batch.numpy()}
        )
        row = {
            "partition": partition,
            "image": dataset.samples[index][0].name,
            "label": "anomaly" if label else "normal",
            "pytorch_score": score.item(),
            "onnx_score": onnx_score.item(),
            "score_error": max_error(score, onnx_score),
            "heatmap_max": float(heatmap.max()),
            "heatmap_error": max_error(heatmap, onnx_heatmap),
        }
        rows.append(row)
        print(
            f"{partition} {row['image']}  score {row['score_error']:.3g}"
            f"  heatmap {row['heatmap_error']:.3g}",
            flush=True,
        )
    return rows


def operating_point(rows, key):
    good = [r[key] for r in rows if r["label"] == "normal"]
    bad = [r[key] for r in rows if r["label"] == "anomaly"]
    threshold = min(bad)
    wins = sum(2 * (x > y) + (x == y) for x in bad for y in good)
    return wins / (2 * len(good) * len(bad)), sum(x >= threshold for x in good)


def parity_metrics(rows):
    val = [r for r in rows if r["partition"] == "val"]
    ref_auc, ref_fr = operating_point(val, "pytorch_score")
    auc, fr = operating_point(val, "onnx_score")
    score = max(r["score_error"] for r in rows)
    heat = max(r["heatmap_error"] for r in rows)
    relative = max(
        r["score_error"] / abs(r["pytorch_score"])
        if r["pytorch_score"]
        else (float("inf") if r["score_error"] else 0.0)
        for r in rows
    )
    peak = max(r["heatmap_max"] for r in rows)
    ratio = heat / peak if peak else (float("inf") if heat else 0.0)
    return dict(
        max_score_error=score,
        max_relative_score_error=relative,
        max_heatmap_error=heat,
        reference_heatmap_max=peak,
        heatmap_error_ratio=ratio,
        reference_auroc=ref_auc,
        onnx_auroc=auc,
        reference_rejected=ref_fr,
        onnx_rejected=fr,
        old_gate_full=max(score, heat) < MAX_ERROR,
        passed=relative <= RELATIVE_LIMIT
        and ratio <= RELATIVE_LIMIT
        and ref_auc == auc
        and ref_fr == fr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--category", default="pcb1")
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    configure_cpu()
    val_csv = ROOT / "splits" / "val.csv"
    # Each training image contributes a 28 x 28 grid before 1% selection.
    train = VisaDataset(
        args.data_root,
        args.data_root / "split_csv/1cls.csv",
        args.category,
        split="train",
    )
    expected_vectors = max(1, len(train) * 28 * 28 // 100)
    val = VisaDataset(args.data_root, val_csv, args.category, resize=RESIZE, crop=CROP)
    fixture_root = ROOT / "tests" / "fixtures" / "visa"
    fixture_datasets = [
        VisaDataset(fixture_root, fixture_root / "1cls.csv", "board", split=split)
        for split in ("train", "test")
    ]
    samples: list[ParitySample] = [
        ("fixture", fixture, index)
        for fixture in fixture_datasets
        for index in range(len(fixture))
    ]
    if len(samples) != 3:
        raise ValueError("Expected exactly three repository fixtures")
    samples.extend(("val", val, index) for index in range(len(val)))
    archive = torch.load(args.bank, weights_only=True, map_location="cpu", mmap=True)
    if archive.get("category", args.category) != args.category:
        raise ValueError("Bank category does not match the requested product")
    if archive["geometry"] != {"resize": RESIZE, "crop": CROP, "letterbox": False}:
        raise ValueError("The saved bank does not use 256 resize and 224 center crop")
    bank = archive["bank"][: archive["counts"][1]].clone()
    if (
        bank.shape != (expected_vectors, 1536)
        or bank.dtype != torch.float32
    ):
        raise ValueError("Unexpected FP32 1% bank shape or dtype")
    extractor = FeatureExtractor(pretrained=False)
    state = load_file(args.weights)
    extractor.backbone.load_state_dict(
        {name: state[name] for name in extractor.backbone.state_dict()}
    )
    model = PatchCoreExport(extractor, bank).eval()
    example = fixture_datasets[0][0][0].unsqueeze(0).contiguous()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=args.output_dir) as temporary_dir:
        pending = Path(temporary_dir) / "model.onnx"
        print("Exporting the trained FP32 graph.", flush=True)
        export_graph(model, example, pending)
        options = session_options()
        session = ort.InferenceSession(
            str(pending), options, providers=["CPUExecutionProvider"]
        )
        rows = compare(model, session, samples)
        del session
        summary = {}
        for partition in ("fixture", "val"):
            group = [row for row in rows if row["partition"] == partition]
            summary[partition] = {
                "images": len(group),
                "max_score_error": max(row["score_error"] for row in group),
                "max_heatmap_error": max(row["heatmap_error"] for row in group),
            }
        with pending.open("rb") as stream:
            model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        with args.weights.open("rb") as stream:
            weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        metrics = parity_metrics(rows)
        passed = metrics["passed"]
        report = {
            "category": args.category,
            **precision_settings(),
            **metrics,
            "relative_limit_inclusive": RELATIVE_LIMIT,
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "device": "CPU",
            "opset": OPSET,
            "bank_shape": list(bank.shape),
            "bank_bytes": bank.numel() * bank.element_size(),
            "artifact_bytes": pending.stat().st_size,
            "artifact_sha256": model_hash,
            "backbone_weights_sha256": weights_hash,
            "val_manifest_sha256": hashlib.sha256(val_csv.read_bytes()).hexdigest(),
            "summary": summary,
            "samples": rows,
        }
        report_name = "parity.json" if passed else "parity_failed.json"
        (args.output_dir / report_name).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
        if not passed:
            pending.replace(args.output_dir / "failed.onnx")
            raise SystemExit("Parity failed. The export was not published.")
        pending.replace(args.output_dir / "model.onnx")


if __name__ == "__main__":
    main()
