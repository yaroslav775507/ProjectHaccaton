import json
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from src.infer import Engine, LOG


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
    return app


app = create_app()
