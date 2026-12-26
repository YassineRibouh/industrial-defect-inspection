"""Explicit precision settings for reproducible scoring."""

import json
from pathlib import Path

import torch


def configure_fp32() -> dict[str, bool]:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return precision_settings()


def precision_settings() -> dict[str, bool]:
    return {
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    }


def record_precision(path: Path) -> None:
    """Supply a JSON sidecar for CSV-only scorers."""
    path.write_text(json.dumps(precision_settings(), indent=2) + "\n", encoding="utf-8")
