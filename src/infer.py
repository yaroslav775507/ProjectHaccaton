"""Local 1m inference for internal fixtures and MarketScreener shadow inputs."""
import argparse
import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from src.common import ROOT, L, STEP, LABELS, FIELDS, read_json
from src.model import load_model
from src.window_contract import CONTRACT, generated_ms, source_window_error
from src.predict import predict_windows as predict_v1
from src.v2.classifier import components, predict_windows as predict_v2

SCHEMA = "internal.direction.v1"
LOG = logging.getLogger("uvicorn.error")


def now_ms():
    return time.time_ns() // 1_000_000


def validate(item, generated, now, max_age, *, external=False):
    if not isinstance(item,dict):
        return "INVALID_ITEM"
    if item.get("state") != "READY":
        return "WARMUP" if item.get("state") == "WARMUP" else "NOT_READY"
    sym = item.get("symbol")
    if not isinstance(sym,str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,48}",sym):
        return "INVALID_SYMBOL"
    if external:
        reason = source_window_error(item, generated)
        if reason:
            return reason
    else:
        if item.get("pointSymbols") != [sym]*L:
            return "UNCONFIRMED_SYMBOL"
        times = item.get("pointTimestamps")
        if (type(item.get("pointCount")) is not int or item["pointCount"]!=L or
            type(item.get("windowStartTimestamp")) is not int or type(item.get("windowEndTimestamp")) is not int or
            not isinstance(times,list) or len(times)!=L or
            any(type(t) is not int or t<0 or t%STEP for t in times)):
            return "INVALID_TIMESTAMPS"
        if (times[0]!=item.get("windowStartTimestamp") or times[-1]!=item.get("windowEndTimestamp")
            or any(b-a!=STEP for a,b in zip(times,times[1:]))):
            return "GAP_OR_ORDER"
    closed = item["windowEndTimestamp"] + STEP
    if generated < closed or generated>now or now < closed:
        return "UNCLOSED_OR_FUTURE"
    if now-closed > max_age:
        return "STALE"
    rows = item.get("features")
    if (not isinstance(rows,list) or len(rows)!=L or any(
        not isinstance(row,list) or len(row)!=6 or
        any(type(x) not in (int,float) for x in row) for row in rows)):
        return "INVALID_SHAPE_OR_TYPE"
    try:
        a = np.asarray(rows,dtype="float64")
    except (ValueError,TypeError,OverflowError):
        return "INVALID_NUMBER"
    _, op, hi, lo, cl, volume = a.T
    if (not np.isfinite(a).all() or (lo<=0).any() or (volume<0).any() or
        (lo>np.minimum(op,cl)).any() or (hi<np.maximum(op,cl)).any()):
        return "INVALID_VALUES"
    return None


def predict_windows(bundle, windows):
    if bundle.get("variant") in ("v2", "flat"):
        return predict_v2(bundle, windows)
    return predict_v1(bundle, windows)


class Engine:
    def __init__(self, db=None, release=None, clock=now_ms, max_age=None, variant=None):
        self.clock = clock
        self.db = Path(db or os.getenv("MS_DB", ROOT/"runtime/state.sqlite3"))
        self.max_age = int(max_age if max_age is not None else os.getenv("MS_MAX_AGE_MS", "90000"))
        self.ready = False
        self.version = None
        try:
            self.variant = variant if variant is not None else os.getenv("MS_VARIANT", "v2")
            if self.variant == "v1":
                self.bundle, meta = load_model(release)
            elif self.variant in ("flat", "v2"):
                from src.v2.release import load
                self.bundle, meta = load(self.variant, release)
            else:
                raise ValueError("unknown MS_VARIANT")
            self.version = meta["model_version"]
            self.db.parent.mkdir(exist_ok=True,parents=True)
            with sqlite3.connect(self.db) as con:
                con.execute("CREATE TABLE IF NOT EXISTS processed (id TEXT PRIMARY KEY, created INTEGER NOT NULL)")
                con.execute("CREATE INDEX IF NOT EXISTS processed_age ON processed(created)")
            self.ready = True
        except Exception as exc:
            LOG.error(json.dumps(dict(event="startup_failed",error=type(exc).__name__)))

    def reserve(self, key, now):
        with sqlite3.connect(self.db, timeout=3) as con:
            con.execute("DELETE FROM processed WHERE created < ?",(now-max(86400000,self.max_age),))
            cur = con.execute("INSERT OR IGNORE INTO processed VALUES (?,?)",(key,now))
            return cur.rowcount == 1

    def process(self, envelope):
        now = self.clock()
        def skip(reason):
            return dict(status="NO_SIGNAL",reason=reason,prediction=None)
        response = dict(schemaVersion=SCHEMA,modelVersion=self.version,timeframe="1m",
                        createdAt=now,items=[])
        external = isinstance(envelope, dict) and "contractVersion" in envelope
        generated = envelope.get("generatedAt") if isinstance(envelope, dict) else None
        if external:
            generated = generated_ms(generated)
            response["mode"] = "shadow"
        if not self.ready:
            response["items"] = [skip("MODEL_OR_STATE_UNAVAILABLE")]
        elif external and envelope["contractVersion"] != CONTRACT:
            response["items"] = [skip("SOURCE_CONTRACT_MISMATCH")]
        elif (not isinstance(envelope,dict) or envelope.get("timeframe")!="1m" or
              envelope.get("featureColumns")!=FIELDS or type(envelope.get("lookbackSteps")) is not int or
              envelope["lookbackSteps"]!=L or
              type(generated) is not int or
              not isinstance(envelope.get("items"),list)):
            response["items"] = [skip("INVALID_ENVELOPE")]
        elif not envelope["items"]:
            response["items"] = [skip("NO_DATA")]
        else:
            for item in envelope["items"]:
                reason = validate(item, generated, now, self.max_age, external=external)
                if reason:
                    result = skip(reason)
                else:
                    try:
                        result = self._run(item,now)
                    except Exception as exc:
                        LOG.error(json.dumps(dict(event="inference_failure",error=type(exc).__name__)))
                        result = skip("INFERENCE_OR_STATE_ERROR")
                if isinstance(item,dict) and isinstance(item.get("symbol"),str):
                    result["symbol"] = item["symbol"][:48]
                if external and isinstance(item, dict):
                    state = item.get("state")
                    result["sourceState"] = state if state in ("READY", "WARMUP") else "UNKNOWN"
                    issue = item.get("reason")
                    if issue in ("gap_detected", "stale_data", "not_enough_points"):
                        result["sourceReason"] = issue
                response["items"].append(result)
        if external and envelope["contractVersion"] == CONTRACT and type(generated) is int:
            response["sourceContractVersion"] = CONTRACT
            response["sourceGeneratedAt"] = generated
            if isinstance(envelope.get("items"), list):
                response["sourceWindowCount"] = len(envelope["items"])
        return response

    def _run(self,item,now):
        end = item["windowEndTimestamp"]
        key = hashlib.sha256(f"{item['symbol']}|1m|{end}|{self.version}".encode()).hexdigest()
        y, p = predict_windows(self.bundle,np.asarray([item["features"]],dtype="float64"))
        if not np.isfinite(p).all() or not np.isclose(p.sum(),1):
            raise ValueError("invalid probability")
        if not self.reserve(key,now):
            return dict(status="NO_SIGNAL",prediction=None,reason="DUPLICATE",processingId=key)
        code = int(y[0])
        result = dict(status="OK",reason=None,processingId=key,windowEndTimestamp=end,
                    windowCloseTimestamp=end+STEP,ageMs=now-end-STEP,price=item["features"][-1][4],
                    prediction=LABELS[code+1],code=code,confidence=float(p[0,code+1]),
                    probabilities=dict(zip(LABELS,p[0].tolist())))
        if self.variant == "v2":
            move, up = components(p)
            policy = self.bundle["policy"]
            result["stages"] = dict(
                movementProbability=float(move[0]),
                upGivenMovement=float(up[0]),
                movementPassed=bool(move[0] >= policy["move_min"]),
                directionPassed=bool(max(up[0], 1-up[0]) >= policy["side_min"]),
                movementThreshold=policy["move_min"],
                directionThreshold=policy["side_min"],
            )
        return result


def main():
    parser = argparse.ArgumentParser(description="Local 1m inference")
    parser.add_argument("fixture",type=Path)
    parser.add_argument("--replay",action="store_true",help="Use fixture time and temporary state")
    parser.add_argument("--variant", choices=("v1", "flat", "v2"))
    args = parser.parse_args()
    envelope = read_json(args.fixture)
    with TemporaryDirectory() as tmp:
        if args.replay:
            generated = envelope.get("generatedAt") if isinstance(envelope, dict) else None
            if isinstance(generated, str):
                generated = generated_ms(generated)
            if type(generated) is not int:
                parser.error("Replay requires a valid generatedAt")
            engine = Engine(Path(tmp)/"demo.db", clock=lambda:generated, variant=args.variant)
        else:
            engine = Engine(variant=args.variant)
        result = engine.process(envelope)
        if args.replay:
            result["mode"] = "replay"
        print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
