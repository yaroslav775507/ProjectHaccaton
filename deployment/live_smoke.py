"""Live MarketScreener smoke: health, window contract, optional model handoff."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.infer import Engine, now_ms
from src.live import diagnose, handoff, inspect_windows, mock_receiver
from src.transport.marketscreener import SourceError
from src.window_contract import generated_ms


def run(*, transport=None, engine=None, now=None):
    report = diagnose(transport=transport, now=now)
    payload = report.pop("payload")
    clock = now if now is not None else now_ms()
    inspection = inspect_windows(payload, now=clock)
    report["inspection"] = inspection
    report["modelReady"] = False
    report["handoff"] = None
    if inspection["invalidReady"]:
        raise SourceError("SOURCE_INVALID_WINDOW")
    owned = TemporaryDirectory() if engine is None else None
    try:
        if engine is None:
            engine = Engine(Path(owned.name)/"live-smoke.sqlite")
        report["modelReady"] = bool(engine.ready)
        if engine.ready:
            generated = generated_ms(payload["generatedAt"])
            if now is not None:
                engine.clock = lambda: now
            if generated is None:
                raise SourceError("SOURCE_INVALID_ENVELOPE")
            client, received = mock_receiver()
            with client:
                delivered = handoff(engine, payload, client, sleep=lambda _: None)
            first, second = delivered["first"], delivered["second"]
            ok = [item for item in first["items"] if item.get("status") == "OK"]
            if delivered["duplicates"] != 0:
                raise SourceError("HANDOFF_DUPLICATE_SENT")
            if any(item.get("reason") != "DUPLICATE" for item in second["items"]
                   if item.get("symbol") in {row.get("symbol") for row in ok}):
                raise SourceError("HANDOFF_DUPLICATE_MISSING")
            if delivered["sent"] != len(ok) or len(received) != len(ok):
                raise SourceError("HANDOFF_COUNT_MISMATCH")
            if ok:
                item = ok[0]
                body = received[0]["items"][0]
                if (body.get("processingId") != item["processingId"] or
                        body.get("windowEndTimestamp") != item["windowEndTimestamp"] or
                        body.get("prediction") not in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD") or
                        type(body.get("confidence")) not in (int, float)):
                    raise SourceError("HANDOFF_FORMAT_MISMATCH")
            report["handoff"] = dict(sent=delivered["sent"], duplicates=delivered["duplicates"],
                                     received=len(received),
                                     statuses=[item.get("reason") or item.get("status")
                                               for item in first["items"]])
        return report
    finally:
        if owned is not None:
            owned.cleanup()


def main():
    try:
        report = run()
    except SourceError as exc:
        print(json.dumps({"status": "NO_SIGNAL", "reason": exc.code,
                          "upstreamStatus": exc.status}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
