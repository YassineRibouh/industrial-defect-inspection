FROM python:3.12-slim-bookworm AS dependencies
COPY requirements/linux-cpu.lock /tmp/linux-cpu.lock
RUN python -m venv /opt/venv && /opt/venv/bin/python -m pip install \
    --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/linux-cpu.lock \
    && /opt/venv/bin/python -m pip check

FROM python:3.12-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 inspector \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin inspector
ENV PATH="/opt/venv/bin:$PATH" PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY configs/local_demo.json configs/
COPY src/defect_inspect/__init__.py src/defect_inspect/inference.py src/defect_inspect/
COPY src/defect_inspect/api/__init__.py src/defect_inspect/api/main.py src/defect_inspect/api/
USER 10001:10001
RUN python -c "import onnxruntime; from defect_inspect.api.main import app; assert '/predict' in app.openapi()['paths']"
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python","-c","import json,urllib.request; assert json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3))['status']=='ok'"]
CMD ["python","-m","uvicorn","defect_inspect.api.main:app","--host","0.0.0.0","--port","8000","--workers","1","--no-proxy-headers","--no-access-log"]
