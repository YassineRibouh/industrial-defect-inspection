"""Exercise the API without private models, data or network requests."""

import base64
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from defect_inspect.api.main import LIMIT, create_app
from defect_inspect.inference import Prediction, prepare


def png() -> bytes:
    f = BytesIO()
    Image.new("RGB", (32, 32), "red").save(f, "PNG")
    return f.getvalue()


class Fake:
    revision = "fixture"
    categories = ("pcb4", "fryum")

    def verify_all(self) -> None:
        pass

    def predict(self, category: str, raw: bytes) -> Prediction:
        prepare(raw)
        return Prediction(
            category,
            1.0 if category == "pcb4" else 0.25,
            1.0,
            np.zeros((224, 224), dtype=np.float32),
        )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(Fake)) as c:
        yield c


def test_catalog(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "revision": "fixture"}
    for path in ("/models", "/categories"):
        assert client.get(path).json() == {
            "categories": ["pcb4", "fryum"],
            "revision": "fixture",
        }


def test_compose_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISA_COMPOSE_DEMO", raising=False)
    with TestClient(create_app(Fake), base_url="http://api:8000") as client:
        assert client.get("/models").status_code == 400
    monkeypatch.setenv("VISA_COMPOSE_DEMO", "1")
    with TestClient(create_app(Fake), base_url="http://api:8000") as client:
        assert client.get("/models").json()["categories"] == ["pcb4", "fryum"]
        response = client.post(
            "/predict",
            data={"category": "pcb4"},
            files={"image": ("sample.png", png(), "image/png")},
        )
        assert response.json()["decision"] == "review"
        assert client.get("/models", headers={"host": "other"}).status_code == 400


def test_docs(client: TestClient) -> None:
    docs = client.get("/docs").text
    assert "/assets/swagger-ui-bundle.js" in docs and "cdn.jsdelivr" not in docs
    assert "/predict" in client.get("/openapi.json").json()["paths"]


@pytest.mark.parametrize(
    ("product", "decision"), [("pcb4", "review"), ("fryum", "no_flag")]
)
def test_prediction(
    client: TestClient, product: str, decision: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        r = client.post(
            "/predict",
            data={"category": product},
            files={"image": ("private.png", png(), "image/png")},
        )
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    d = r.json()
    assert (
        d["decision"] == decision and d["category"] == product and d["threshold"] == 1
    )
    assert d["queue_ms"] >= 0 and d["inference_ms"] >= 0
    assert r.headers["x-request-id"] in caplog.text and "private.png" not in caplog.text
    with Image.open(BytesIO(base64.b64decode(d["heatmap_png_base64"]))) as im:
        assert im.size == (224, 224) and im.format == "PNG"


@pytest.mark.parametrize(
    ("category", "raw"), [("wrong", png()), ("pcb4", b""), ("pcb4", b"bad")]
)
def test_rejected_input(client: TestClient, category: str, raw: bytes) -> None:
    assert (
        client.post(
            "/predict", data={"category": category}, files={"image": ("x", raw)}
        ).status_code
        == 422
    )


def test_limits(client: TestClient) -> None:
    assert client.post("/predict", data={"category": "pcb4"}).status_code == 422
    assert (
        client.post(
            "/predict",
            data={"category": "pcb4"},
            files={"image": ("x", bytes(LIMIT + 1))},
        ).status_code
        == 413
    )
    assert (
        client.post("/predict", headers={"origin": "https://example.org"}).status_code
        == 403
    )
    assert client.get("/health", headers={"host": "example.org"}).status_code == 400


def test_corrupt_bundle() -> None:
    class Broken(Fake):
        def verify_all(self) -> None:
            raise ValueError("corrupt")

    with pytest.raises(ValueError, match="corrupt"), TestClient(create_app(Broken)):
        pass


def test_failure_is_private() -> None:
    class Broken(Fake):
        def predict(self, category: str, raw: bytes) -> Prediction:
            raise RuntimeError("private/file.onnx")

    with TestClient(create_app(Broken)) as c:
        r = c.post("/predict", data={"category": "pcb4"}, files={"image": ("x", png())})
        assert r.status_code == 503 and "private" not in r.text


def test_health_during_prediction() -> None:
    started, release = Event(), Event()

    class Blocked(Fake):
        def predict(self, category: str, raw: bytes) -> Prediction:
            started.set()
            assert release.wait(5)
            return super().predict(category, raw)

    with TestClient(create_app(Blocked)) as c, ThreadPoolExecutor(1) as pool:
        future = pool.submit(
            c.post, "/predict", data={"category": "pcb4"}, files={"image": ("x", png())}
        )
        try:
            assert started.wait(5)
            assert c.get("/health").status_code == 200
        finally:
            release.set()
        assert future.result().status_code == 200
