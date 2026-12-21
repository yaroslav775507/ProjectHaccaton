FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MS_RELEASE=/app \
    MS_DB=/app/runtime/state.sqlite3 \
    MS_MAX_AGE_MS=90000 \
    MS_VARIANT=v2

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY configs ./configs
COPY deployment ./deployment
COPY fixtures ./fixtures
COPY manifests ./manifests
COPY reports ./reports
COPY src ./src
COPY tests ./tests
COPY dashboard/public ./dashboard/public

RUN mkdir -p /app/artifacts /app/runtime

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2)" || exit 1

CMD ["python", "-m", "uvicorn", "src.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
