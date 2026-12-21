import os
import re
from collections import Counter
from threading import Lock

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from threadpoolctl import threadpool_limits

from src.common import FIELDS, L, STEP
from src.infer import now_ms, validate
from src.transport import marketscreener as source
from src.window_contract import CONTRACT, generated_ms
from dashboard.backend.models import predict

router = APIRouter()
_fetch_lock = Lock()
_snapshot = None


def configured():
    try:
        source._auth()
    except (source.SourceError, ValueError, TypeError):
        return False
    return True


def snapshot():
    # Share a single source response across tabs and instrument changes.
    global _snapshot
    with _fetch_lock:
        now = now_ms()
        if _snapshot and 0 <= now - _snapshot[0] < 15000:
            return _snapshot[1]
        try:
            data = source.fetch_windows()
        except source.SourceError as exc:
            message = {
                "CREDENTIALS_UNAVAILABLE": "Укажите MS_API_USERNAME и MS_API_PASSWORD в .venv/.env.",
                "UNSAFE_CREDENTIAL_FILE": "Проверьте права .venv/.env (0600) и отсутствие символьной ссылки.",
                "SOURCE_AUTH_FAILED": "MarketScreener отклонил логин или пароль.",
                "SOURCE_UNREACHABLE": "MarketScreener недоступен. Проверьте соединение.",
            }.get(exc.code, "Ошибка ответа MarketScreener.")
            raise HTTPException(502, message) from None
        if (not isinstance(data, dict) or data.get("contractVersion") != CONTRACT
                or data.get("timeframe") != "1m" or data.get("featureColumns") != FIELDS
                or type(data.get("lookbackSteps")) is not int or data["lookbackSteps"] != L
                or generated_ms(data.get("generatedAt")) is None or not isinstance(data.get("items"), list)):
            raise HTTPException(502, "Неверный формат окна MarketScreener.")
        _snapshot = (now_ms(), data)
        return data


@router.post("/api/live")
def live(request: Request, response: Response, key: str = "v2", symbol: str = ""):
    # Require a local, same-origin UI. No credentials or destination from the browser.
    if (request.url.hostname not in ("127.0.0.1", "localhost", "::1")
            or request.headers.get("origin") != str(request.base_url).rstrip("/")
            or request.headers.get("x-dashboard") != "live"):
        raise HTTPException(403, "Откройте дашборд на localhost.")
    response.headers["Cache-Control"] = "no-store"
    if key not in ("v1", "flat", "v2"):
        raise HTTPException(400, "Неизвестная модель.")
    data = snapshot()
    generated = generated_ms(data["generatedAt"])
    now = now_ms()
    age = int(os.getenv("MS_MAX_AGE_MS", "90000"))
    items = [i for i in data["items"] if isinstance(i, dict) and isinstance(i.get("symbol"), str)
             and re.fullmatch(r"[a-zA-Z0-9._-]{1,48}", i["symbol"])]
    counts = Counter(i["symbol"] for i in items)
    windows = {}
    for item in items:
        name = item["symbol"]
        reason = ("DUPLICATE" if counts[name] > 1 else
                  validate(item, generated, now, age, external=True))
        windows[name] = (item, reason)
    names = sorted(windows, key=lambda s: (windows[s][1] is not None, s))
    selected = symbol or next(iter(names), "")
    item, reason = windows.get(selected, (None, "NO_DATA"))
    result = dict(symbols=names, symbol=selected, generated=generated, reason=reason,
                  ready=sum(r is None for _, r in windows.values()))
    if reason:
        return result
    try:
        with request.app.state.model_lock, threadpool_limits(limits=2):
            bundle, meta = request.app.state.load_model(key)
            y, p = predict(key, bundle, np.asarray([item["features"]], dtype="float64"))
            if (y.shape != (1,) or y[0] not in (-1, 0, 1) or p.shape != (1, 3)
                    or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1)):
                raise ValueError
    except Exception:
        raise HTTPException(503, "Проверьте веса модели и версии зависимостей.") from None
    closed = item["windowEndTimestamp"] + STEP
    remaining = closed + age - now_ms()
    if remaining <= 0:
        return dict(result, reason="STALE")
    return dict(result, version=meta["model_version"], closed=closed, ttl=remaining,
                row=[int(y[0]), *p[0].tolist()],
                bars=[[i, *row[1:], row[0]] for i, row in enumerate(item["features"], 1)])
