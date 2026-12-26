"""On-demand CPU inspection using a pinned local PatchCore bundle."""

import hashlib
import json
import math
from dataclasses import dataclass
from importlib import import_module
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import PIL
from numpy.typing import NDArray
from PIL import Image

RUNTIME = {"numpy": "2.2.6", "pillow": "13.0.0", "ort": "1.24.4"}
CONFIG = {"threads": 4, "inter_op_threads": 0, "flush_denormal": True}
PREPROCESS = {
    "resize": 256,
    "crop": 224,
    "mode": "RGB",
    "resample": "bilinear",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def verified_json(path: Path, expected: str) -> dict[str, Any]:
    raw = path.read_bytes()
    check(
        hashlib.sha256(raw).hexdigest() == expected, f"Checksum mismatch: {path.name}"
    )
    result: dict[str, Any] = json.loads(raw)
    return result


class InvalidImage(ValueError):
    """User-supplied bytes cannot be decoded within the inspection limits."""


def prepare(raw: bytes) -> NDArray[np.float32]:
    if not 0 < len(raw) <= 16 * 1024**2:
        raise InvalidImage("Expected an image up to 16 MiB")
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as im:
            w, h = im.size
            if (
                w * h > 24_000_000
                or max(w, h) > 16 * min(w, h)
                or getattr(im, "is_animated", False)
            ):
                raise InvalidImage("Unsupported image dimensions or animation")
            size = (w * 256 // min(w, h), h * 256 // min(w, h))
            x, y = (round((s - 224) / 2) for s in size)
            rgb = (
                im.convert("RGB")
                .resize(size, Image.Resampling.BILINEAR)
                .crop((x, y, x + 224, y + 224))
            )
    except (OSError, Image.DecompressionBombError, SyntaxError, ValueError) as exc:
        raise InvalidImage("Invalid JPEG or PNG") from exc
    pixels = np.asarray(rgb, dtype=np.float32) / np.float32(255)
    norm = (pixels - np.array(PREPROCESS["mean"], dtype=np.float32)) / np.array(
        PREPROCESS["std"], dtype=np.float32
    )
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[None], dtype=np.float32)


@dataclass(frozen=True)
class Prediction:
    category: str
    score: float
    threshold: float
    heatmap: NDArray[np.float32]

    @property
    def review(self) -> bool:
        return self.score >= self.threshold

    def heatmap_png(self) -> bytes:
        """Relative intensity in crop coordinates. Never used for scoring."""
        low, high = float(self.heatmap.min()), float(self.heatmap.max())
        pixels = np.zeros(self.heatmap.shape, dtype=np.uint8)
        if high > low:
            pixels = np.rint((self.heatmap - low) / (high - low) * 255).astype(np.uint8)
        out = BytesIO()
        Image.fromarray(pixels).save(out, format="PNG")
        return out.getvalue()


class Inspector:
    """One serialized worker. Verify metadata up front and weights on each load."""

    def __init__(self, folder: Path, manifest_sha256: str) -> None:
        self.folder = folder
        root = verified_json(folder / "manifest.json", manifest_sha256)
        check(
            root["runtime"] == RUNTIME
            and root["config"] == CONFIG
            and root["preprocess"] == PREPROCESS
            and root["comparison"] == ">=",
            "Unsupported runtime contract",
        )
        self.revision = str(root["revision"])
        self._models: dict[str, tuple[str, float]] = {}
        for c, h in root["categories"].items():
            check(c.isascii() and c.replace("_", "").isalnum(), "Invalid category")
            meta = verified_json(folder / c / "manifest.json", h)
            cut = verified_json(folder / c / "threshold.json", meta["threshold_sha256"])
            t = float(cut["threshold"])
            check(
                meta["category"] == cut["category"] == c
                and math.isfinite(t)
                and t == float(np.float32(t)),
                "Invalid threshold metadata",
            )
            self._models[c] = (meta["model_sha256"], t)
        self._lock = Lock()
        self._session: Any = None
        self._active: str | None = None

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(self._models)

    def verify_all(self) -> None:
        for c, (expected, _) in self._models.items():
            check(
                digest(self.folder / c / "model.onnx") == expected,
                f"Model checksum mismatch: {c}",
            )

    def _load(self, c: str) -> Any:
        ort = import_module("onnxruntime")
        check(
            {"numpy": np.__version__, "pillow": PIL.__version__, "ort": ort.__version__}
            == RUNTIME,
            "Install pinned local runtime versions",
        )
        p = self.folder / c / "model.onnx"
        check(digest(p) == self._models[c][0], f"Model checksum mismatch: {c}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 0
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.set_denormal_as_zero", "1")
        session = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        session.disable_fallback()
        check(
            session.get_providers() == ["CPUExecutionProvider"], "Unexpected provider"
        )
        return session

    def predict(self, category: str, raw: bytes) -> Prediction:
        check(category in self._models, "Unknown product category")
        with self._lock:
            data = prepare(raw)
            if category != self._active:
                self._active = None
                self._session = None
                self._session = self._load(category)
                self._active = category
            output, heat = self._session.run(["score", "heatmap"], {"image": data})
            score = float(output.item())
            check(
                math.isfinite(score)
                and heat.shape == (1, 1, 224, 224)
                and heat.dtype == np.float32
                and bool(np.isfinite(heat).all()),
                "Invalid model output",
            )
            return Prediction(
                category, score, self._models[category][1], heat[0, 0].copy()
            )
