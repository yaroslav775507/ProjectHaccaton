"""Replay confirmed local candles without touching the live API's idempotency state."""
import logging
from functools import lru_cache
from threading import RLock

import numpy as np
from fastapi import FastAPI, HTTPException
from dashboard.backend.live import configured, router
from fastapi.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from src.common import C, CACHE, H, L, MAN, ROOT, STEP, bounds, ms, read_json, sha
from src.labels import direction
from dashboard.backend.models import MODELS, available, load_variant, predict

app = FastAPI(title="MarketScreener Replay")
log = logging.getLogger("uvicorn.error")
lock = RLock()


@lru_cache(maxsize=1)
def dataset():
    meta = read_json(MAN/"dataset-manifest.json")
    calendar = {s: [] for s in meta["symbols"] if (CACHE/"series"/(s+".npz")).is_file()}
    for file in meta["files"]:
        day, name = file["path"].split("/")[-2:]
        symbol = name.removesuffix(".csv")
        if symbol in calendar:
            calendar[symbol].append(day)
    return meta["series_sha256"], calendar


@app.get("/api/catalog")
def catalog():
    return dict(symbols=dataset()[1], liveConfigured=configured(), models=[
        dict(id=k, name=name, description=desc, available=available(k))
        for k, (name, desc) in MODELS.items()],
        horizon=H, lookback=L, intervals=C["intervals_utc_exclusive_end"])


@lru_cache(maxsize=6)
def series(symbol):
    path = CACHE/"series"/(symbol+".npz")
    if sha(path) != dataset()[0][symbol]:
        raise HTTPException(409, "Контрольная сумма истории не совпадает с манифестом")
    with np.load(path) as a:
        return a["timestamp"], a["data"]


def build_day(ts, a, date):
    start = ms(date)
    lo, hi = next(bounds(k) for k in C["intervals_utc_exclusive_end"]
                  if bounds(k)[0] <= start < bounds(k)[1])
    ids = np.flatnonzero((ts >= start) & (ts < start+1440*STEP))
    if not len(ids):
        raise HTTPException(404, "Нет свечей за выбранную дату")
    # The source audit enforces a strictly increasing minute grid.
    before = np.maximum(0, ids-L+1)
    valid = (ts[before] >= lo) & (ts[ids]-ts[before] == (L-1)*STEP)
    ends = ids[valid]
    windows = a[ends[:, None] + np.arange(1-L, 1)]
    after = np.minimum(len(ts)-1, ends+H)
    complete = (ts[after] < hi) & (ts[after]-ts[ends] == H*STEP)
    truth = np.full(len(ids), None, dtype=object)
    if complete.any():
        future = a[ends[complete, None]+np.arange(1,H+1), 4]
        truth[np.flatnonzero(valid)[complete]] = direction(windows[complete, :, 4], future)
    bars = np.column_stack(((ts[ids]-start)//STEP, a[ids, 1:], a[ids, 0])).tolist()
    return dict(bars=bars, truth=truth.tolist()), np.flatnonzero(valid), windows


@lru_cache(maxsize=8)
def day(symbol, date):
    if date not in dataset()[1].get(symbol, []):
        raise HTTPException(404, "Нет истории для этого инструмента и даты")
    return build_day(*series(symbol), date)


@app.get("/api/history/{symbol}/{date}")
def history(symbol: str, date: str):
    return day(symbol, date)[0]


@lru_cache(maxsize=24)
def model(key):
    return load_variant(key)


@lru_cache(maxsize=64)
def calculate(symbol, date, key):
    history, indices, windows = day(symbol, date)
    bundle, meta = model(key)
    result = [None] * len(history["bars"])
    if len(indices):
        with threadpool_limits(limits=2):
            y, p = predict(key, bundle, windows)
        if y.shape != (len(indices),) or not np.isin(y, [-1, 0, 1]).all():
            raise ValueError("invalid labels")
        if p is not None and (p.shape != (len(indices), 3) or not np.isfinite(p).all()
                              or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)):
            raise ValueError("invalid probabilities")
        for j, i in enumerate(indices):
            probs = [None] * 3 if p is None else p[j].tolist()
            result[i] = [int(y[j]), *probs]
    return dict(id=key, version=meta["model_version"], predictions=result)


@app.get("/api/predictions/{symbol}/{date}/{key}")
def predictions(symbol: str, date: str, key: str):
    if key not in MODELS:
        raise HTTPException(404, "Модель не зарегистрирована")
    try:
        with lock:
            return calculate(symbol, date, key)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Replay failed: %s", key)
        raise HTTPException(503, "Модель недоступна. Проверьте сборку и версию окружения.") from exc


app.state.model_lock = lock
app.state.load_model = model
app.include_router(router)
app.mount("/", StaticFiles(directory=ROOT/"dashboard"/"frontend"/"public", html=True), name="dashboard")
