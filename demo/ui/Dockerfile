FROM python:3.12-slim-bookworm
WORKDIR /ui
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt && python -m pip check
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_TEMP_DIR=/tmp/gradio NO_PROXY=*
COPY app.py check.py style.css ./
USER 10001:10001
HEALTHCHECK --interval=10s --timeout=5s --start-period=45s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=3)"]
CMD ["python","app.py"]
