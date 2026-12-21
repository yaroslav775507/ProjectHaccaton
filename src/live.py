"""Read MarketScreener windows, inspect the contract and optionally hand off locally."""
import argparse
import json
import sys
import time
from collections import Counter

import httpx

from src.common import FIELDS, L
from src.infer import Engine, now_ms, validate
from src.transport import deliver
from src.transport.marketscreener import (SourceError, fetch_dataset_health, fetch_windows,
                                          fetch_windows_health)
from src.window_contract import CONTRACT, generated_ms


def pull(engine, ready_only=False):
    if not engine.ready:
        raise SourceError("MODEL_OR_STATE_UNAVAILABLE")
    payload = fetch_windows(ready_only)
    result = engine.process(payload)
    if any(item.get("reason") == "INVALID_ENVELOPE" for item in result["items"]):
        raise SourceError("SOURCE_INVALID_ENVELOPE")
    return result


def error_response(exc):
    return {"mode": "shadow", "status": "NO_SIGNAL", "prediction": None,
            "reason": exc.code, "upstreamStatus": exc.status}


def inspect_windows(payload, now=None, max_age=90_000):
    """Check the native envelope and READY windows without loading a model."""
    generated = generated_ms(payload.get("generatedAt")) if isinstance(payload, dict) else None
    clock = now if now is not None else now_ms()
    if (not isinstance(payload, dict) or payload.get("contractVersion") != CONTRACT or
            payload.get("timeframe") != "1m" or payload.get("featureColumns") != FIELDS or
            type(payload.get("lookbackSteps")) is not int or payload["lookbackSteps"] != L or
            type(generated) is not int or not isinstance(payload.get("items"), list)):
        raise SourceError("SOURCE_INVALID_ENVELOPE")
    reasons = Counter()
    ready, invalid_ready = [], []
    for item in payload["items"]:
        reason = validate(item, generated, clock, max_age, external=True)
        reasons[reason or "READY"] += 1
        if reason is None:
            ready.append(item.get("symbol"))
        elif isinstance(item, dict) and item.get("state") == "READY":
            invalid_ready.append(dict(symbol=item.get("symbol"), reason=reason))
    return dict(generatedAt=generated, itemCount=len(payload["items"]),
                readyCount=len(ready), invalidReady=invalid_ready,
                reasons=dict(reasons), readySymbols=ready)


def diagnose(*, transport=None, now=None):
    dataset = fetch_dataset_health(transport=transport)
    windows = fetch_windows_health(transport=transport)
    payload = fetch_windows(False, transport=transport)
    inspection = inspect_windows(payload, now=now)
    ready_only = fetch_windows(True, transport=transport)
    ready_inspection = inspect_windows(ready_only, now=now)
    return dict(datasetHealth=dataset, windowsHealth=windows, inspection=inspection,
                readyOnly=ready_inspection, payload=payload)


def mock_receiver():
    received = []

    def receive(req):
        body = json.loads(req.content)
        received.append(body)
        return httpx.Response(200, json={"accepted": True})

    client = httpx.Client(transport=httpx.MockTransport(receive),
                          base_url="https://receiver.invalid")
    return client, received


def handoff(engine, payload, client, sleep=time.sleep):
    first = engine.process(payload)
    second = engine.process(payload)
    sent = deliver(client, first, sleep=sleep)
    duplicates = deliver(client, second, sleep=sleep)
    return dict(first=first, second=second, sent=sent, duplicates=duplicates)


def main():
    parser = argparse.ArgumentParser(description="MarketScreener 1m shadow inference")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Fetch once now (default)")
    mode.add_argument("--watch", action="store_true", help="Fetch each minute at :30 until Ctrl+C")
    mode.add_argument("--diagnose", action="store_true",
                      help="Check API health and window contract without a model")
    parser.add_argument("--ready-only", action="store_true", help="Omit upstream WARMUP items")
    parser.add_argument("--deliver", action="store_true",
                        help="Hand successful predictions to the local mock receiver")
    parser.add_argument("--variant", choices=("v1", "flat", "v2"))
    args = parser.parse_args()
    if args.diagnose:
        try:
            report = diagnose()
        except SourceError as exc:
            print(json.dumps(error_response(exc)), file=sys.stderr, flush=True)
            return 1
        report.pop("payload")
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
        return 1 if report["inspection"]["invalidReady"] else 0
    engine = Engine(variant=args.variant)
    try:
        while True:
            if args.watch:
                time.sleep((30 - time.time()) % 60)
            try:
                response = pull(engine, args.ready_only)
            except SourceError as exc:
                print(json.dumps(error_response(exc)), file=sys.stderr, flush=True)
                transient = exc.code == "SOURCE_UNREACHABLE" or exc.status in (500, 502, 503, 504)
                if not args.watch or not transient:
                    return 1
            else:
                if args.deliver:
                    client, received = mock_receiver()
                    with client:
                        sent = deliver(client, response)
                    response = dict(response, delivered=sent, received=len(received))
                print(json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)
            if not args.watch:
                return 0
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
