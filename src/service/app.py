import json
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from src.infer import Engine, LOG
from src.live import error_response, pull
from src.transport.marketscreener import SourceError


def create_app(engine=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = engine or Engine()
        yield

    app = FastAPI(title="MarketScreener · Direction 1m",version="2.0",lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"alive":True}

    @app.get("/ready")
    def ready():
        e = app.state.engine
        return JSONResponse({"ready":e.ready,"modelVersion":e.version},status_code=200 if e.ready else 503)

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request: Request, exc: RequestValidationError):
        return JSONResponse({"status":"NO_SIGNAL","reason":"INVALID_JSON_BODY","prediction":None},
                            status_code=422)

    @app.post("/v1/direction")
    def direction(payload:dict):
        start = time.monotonic()
        e = app.state.engine
        result = e.process(payload)
        LOG.info(json.dumps(dict(event="direction",version=e.version,
                 latencyMs=round((time.monotonic()-start)*1000,2),
                 statuses=[r["reason"] or r["status"] for r in result["items"]])))
        return JSONResponse(result,status_code=200 if e.ready else 503)

    @app.post("/v1/direction/live")
    def direction_live(request: Request, readyOnly: bool = False):
        # This action uses the local account. Do not expose it through a public API.
        if (request.client is None or request.client.host not in ("127.0.0.1", "::1") or
                request.headers.get("sec-fetch-site") in ("cross-site", "same-site")):
            return JSONResponse(error_response(SourceError("LOCAL_ONLY")), status_code=403)
        started = time.monotonic()
        try:
            result = pull(app.state.engine, readyOnly)
        except SourceError as exc:
            code = 503 if exc.code in ("MODEL_OR_STATE_UNAVAILABLE", "CREDENTIALS_UNAVAILABLE",
                                       "UNSAFE_CREDENTIAL_FILE") else 502
            LOG.warning(json.dumps({"event":"live_failure","code":exc.code,"http":exc.status}))
            return JSONResponse(error_response(exc), status_code=code)
        LOG.info(json.dumps({"event":"live_direction","version":app.state.engine.version,
                             "latencyMs":round(1000*(time.monotonic()-started),2),
                             "windows":result.get("sourceWindowCount"),
                             "processed":sum(item["status"]=="OK" for item in result["items"])}))
        return result

    return app


app = create_app()
