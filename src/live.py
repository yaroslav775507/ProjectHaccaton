"""Read MarketScreener windows and run the local model, with no external output."""
import argparse
import json
import sys
import time

from src.infer import Engine
from src.transport.marketscreener import SourceError, fetch_windows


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


def main():
    parser = argparse.ArgumentParser(description="MarketScreener 1m shadow inference")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Fetch once now (default)")
    mode.add_argument("--watch", action="store_true", help="Fetch each minute at :30 until Ctrl+C")
    parser.add_argument("--ready-only", action="store_true", help="Omit upstream WARMUP items")
    parser.add_argument("--variant", choices=("v1", "flat", "v2"))
    args = parser.parse_args()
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
                print(json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)
            if not args.watch:
                return 0
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
