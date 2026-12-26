"""Loopback-only FastAPI adapter for the P1 inspector."""

import base64
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Literal, Protocol
from uuid import uuid4

import anyio
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from defect_inspect.inference import Inspector, InvalidImage, Prediction

ROOT = Path(__file__).resolve().parents[3]
LIMIT = 16 * 1024**2
LOG = logging.getLogger("uvicorn.error")


class Engine(Protocol):
    @property
    def revision(self) -> str: ...
    @property
    def categories(self) -> tuple[str, ...]: ...
    def verify_all(self) -> None: ...
    def predict(self, category: str, raw: bytes) -> Prediction: ...


def local_engine() -> Inspector:
    pin = json.loads((ROOT / "configs/local_demo.json").read_bytes())
    return Inspector(ROOT / "models" / pin["revision"], pin["manifest_sha256"])


class Result(BaseModel):
    revision: str
    category: str
    score: float
    threshold: float
    decision: Literal["review", "no_flag"]
    heatmap_png_base64: str = Field(
        description="Relative grayscale PNG in the 224 x 224 center crop. Brightness is not a probability."
    )
    queue_ms: float
    inference_ms: float = Field(
        description="Includes image preparation and any model switch, excludes PNG encoding."
    )


def create_app(factory: Callable[[], Engine] = local_engine) -> FastAPI:
    engine: Engine
    lock: anyio.Lock
    slots: anyio.CapacityLimiter

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal engine, lock, slots
        engine = factory()
        engine.verify_all()
        lock = anyio.Lock()
        slots = anyio.CapacityLimiter(4)
        yield

    app = FastAPI(
        title="VisA inspection",
        version="1.0",
        lifespan=lifespan,
        description="Local validation demo. A flag requests human review. A low score does not certify a part.",
        docs_url=None,
        redoc_url=None,
    )
    hosts = ["127.0.0.1", "localhost", "testserver"]
    if os.getenv("VISA_COMPOSE_DEMO") == "1":
        hosts.append("api")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    app.mount(
        "/assets",
        StaticFiles(directory=str(files("fastapi_offline") / "static")),
        name="assets",
    )

    @app.get("/docs", include_in_schema=False)
    def docs() -> HTMLResponse:
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title="VisA · Local API",
            swagger_js_url="/assets/swagger-ui-bundle.js",
            swagger_css_url="/assets/swagger-ui.css",
            swagger_favicon_url="/assets/favicon.png",
            swagger_ui_parameters={"validatorUrl": None},
        )

    @app.exception_handler(RequestValidationError)
    async def bad_form(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"detail": "Supply a category and image file as multipart form data."}, 422
        )

    @app.middleware("http")
    async def requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method != "POST":
            return await call_next(request)
        start = time.perf_counter()
        request_id = uuid4().hex
        origin = request.headers.get("origin")
        length = request.headers.get("content-length", "")
        if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            response: Response = JSONResponse(
                {"detail": "Cross-origin upload refused."}, 403
            )
        elif (
            not length.isdecimal()
            or len(length) > 12
            or "transfer-encoding" in request.headers
        ):
            response = JSONResponse({"detail": "Send Content-Length."}, 411)
        elif int(length) > LIMIT + 65536:
            response = JSONResponse({"detail": "Request too large."}, 413)
        else:
            try:
                slots.acquire_nowait()
            except anyio.WouldBlock:
                response = JSONResponse(
                    {"detail": "Inspector busy."}, 503, headers={"Retry-After": "1"}
                )
            else:
                try:
                    response = await call_next(request)
                finally:
                    slots.release()
        response.headers["X-Request-ID"] = request_id
        response.headers["Cache-Control"] = "no-store"
        LOG.info(
            json.dumps(
                dict(
                    event="inspection",
                    request_id=request_id,
                    status=response.status_code,
                    elapsed_ms=round((time.perf_counter() - start) * 1000, 3),
                    **getattr(request.state, "metrics", {}),
                )
            )
        )
        return response

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "revision": engine.revision}

    @app.get("/categories", include_in_schema=False)
    @app.get("/models")
    async def models() -> dict[str, object]:
        return {"revision": engine.revision, "categories": engine.categories}

    @app.post(
        "/predict",
        responses={
            413: {"description": "Upload too large"},
            503: {"description": "Busy or unavailable"},
        },
    )
    async def predict(
        request: Request,
        category: Annotated[str, Form(max_length=64)],
        image: UploadFile,
    ) -> Result:
        """Submit one JPEG or PNG up to 16 MiB and a category from GET /models."""
        if category not in engine.categories:
            raise HTTPException(422, "Unknown product category.")
        if image.size is not None and image.size > LIMIT:
            raise HTTPException(413, "Image exceeds 16 MiB.")
        queued = time.perf_counter()
        async with lock:
            started = time.perf_counter()
            raw = await image.read(LIMIT + 1)
            if len(raw) > LIMIT:
                raise HTTPException(413, "Image exceeds 16 MiB.")
            begin = time.perf_counter()
            try:
                prediction = await anyio.to_thread.run_sync(
                    engine.predict, category, raw
                )
                elapsed = time.perf_counter() - begin
                png = await anyio.to_thread.run_sync(prediction.heatmap_png)
            except InvalidImage:
                raise HTTPException(
                    422, "Invalid or unsupported JPEG or PNG."
                ) from None
            except Exception as exc:
                LOG.error(
                    json.dumps(
                        {"event": "inference_failed", "type": type(exc).__name__}
                    )
                )
                raise HTTPException(503, "Inspection unavailable.") from None
        queue_ms = round((started - queued) * 1000, 3)
        inference_ms = round(elapsed * 1000, 3)
        request.state.metrics = dict(
            category=category, queue_ms=queue_ms, inference_ms=inference_ms
        )
        return Result(
            revision=engine.revision,
            category=category,
            score=prediction.score,
            threshold=prediction.threshold,
            decision="review" if prediction.review else "no_flag",
            queue_ms=queue_ms,
            inference_ms=inference_ms,
            heatmap_png_base64=base64.b64encode(png).decode("ascii"),
        )

    return app


app = create_app()
