"""Shared CPU deployment settings for export, benchmarking and serving."""

import json
from pathlib import Path

import onnxruntime as ort
import torch

from defect_inspect.scoring import configure_fp32

CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/runtime.json").read_text()
)


def configure_cpu():
    if not torch.set_flush_denormal(CONFIG["flush_denormal"]):
        raise RuntimeError("CPU denormal handling is unavailable")
    torch.set_num_threads(CONFIG["threads"])
    return configure_fp32()


def session_options():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = CONFIG["threads"]
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.inter_op_num_threads = CONFIG["inter_op_threads"]
    opts.add_session_config_entry(
        "session.set_denormal_as_zero", str(int(CONFIG["flush_denormal"]))
    )
    return opts
