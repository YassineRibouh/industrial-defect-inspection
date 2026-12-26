"""Tiny fixtures for the offline pipeline. No runtime download or dataset."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from defect_inspect.inference import (
    CONFIG,
    PREPROCESS,
    RUNTIME,
    Inspector,
    Prediction,
    digest,
    prepare,
)


def png() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (280, 400), "red").save(buf, "PNG")
    return buf.getvalue()


def bundle(root: Path) -> str:
    def write(path: Path, data: object) -> str:
        path.write_text(json.dumps(data), encoding="utf8")
        return digest(path)

    entries = {}
    for c in ("a", "b"):
        p = root / c
        p.mkdir()
        (p / "model.onnx").write_bytes(b"fixture")
        t = write(p / "threshold.json", dict(category=c, threshold=1.0))
        entries[c] = write(
            p / "manifest.json",
            dict(category=c, threshold_sha256=t, model_sha256=digest(p / "model.onnx")),
        )
    return write(
        root / "manifest.json",
        dict(
            runtime=RUNTIME,
            config=CONFIG,
            preprocess=PREPROCESS,
            comparison=">=",
            revision="test",
            categories=entries,
        ),
    )


@pytest.mark.parametrize(
    "file", ["manifest.json", "a/manifest.json", "a/threshold.json", "a/model.onnx"]
)
def test_corrupt(tmp_path: Path, file: str) -> None:
    pin = bundle(tmp_path)
    (tmp_path / file).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum|Checksum"):
        Inspector(tmp_path, pin).verify_all()


def test_preprocess() -> None:
    a = prepare(png())
    assert (
        a.dtype == np.float32 and a.shape == (1, 3, 224, 224) and a.flags.c_contiguous
    )
    np.testing.assert_allclose(
        a[0, :, 0, 0], [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225], rtol=1e-6
    )


@pytest.mark.parametrize(
    "raw",
    [b"", b"unreadable", b"x" * (16 * 1024**2 + 1)],
    ids=["empty", "invalid", "oversized"],
)
def test_bad_input(raw: bytes) -> None:
    with pytest.raises(ValueError):
        prepare(raw)


def test_cutoff_and_png() -> None:
    heat = np.zeros((224, 224), dtype=np.float32)
    assert not Prediction("a", float(np.nextafter(1.0, 0.0)), 1.0, heat).review
    p = Prediction("a", 1.0, 1.0, heat)
    assert p.review
    with Image.open(BytesIO(p.heatmap_png())) as im:
        assert (
            im.format == "PNG" and im.size == (224, 224) and im.getextrema() == (0, 0)
        )
    heat[0, 0] = 1
    with Image.open(BytesIO(p.heatmap_png())) as im:
        assert im.getextrema() == (0, 255)


def test_session_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loads = []

    class Fake:
        def run(
            self, names: list[str], feeds: dict[str, object]
        ) -> tuple[object, object]:
            assert names == ["score", "heatmap"] and "image" in feeds
            return np.array([1.0]), np.zeros((1, 1, 224, 224), dtype=np.float32)

    def load(c: str) -> Fake:
        loads.append(c)
        return Fake()

    engine = Inspector(tmp_path, bundle(tmp_path))
    monkeypatch.setattr(engine, "_load", load)
    with pytest.raises(ValueError, match="Unknown"):
        engine.predict("../bad", png())
    for c in ("a", "a", "b", "a"):
        assert engine.predict(c, png()).review
    assert loads == ["a", "b", "a"]
