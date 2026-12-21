import json
from concurrent.futures import ThreadPoolExecutor
from shutil import copytree
import httpx
import pytest
from fastapi.testclient import TestClient
from src.common import ROOT, STEP, read_json
from src.demo import demo
from src.infer import Engine
from src.service.app import create_app
from src.transport import deliver


@pytest.fixture
def payload():
    return read_json(ROOT/"fixtures/ready.json")


@pytest.fixture
def engine(tmp_path,payload):
    now=payload["generatedAt"]
    return Engine(tmp_path/"db",clock=lambda:now)


def test_complete_dry_run():
    expected=read_json(ROOT/"fixtures/expected.json")
    out=demo(variant="v1")
    assert out["schemaVersion"]==expected.pop("schemaVersion")
    item=out["items"][0]
    assert item["probabilities"]==pytest.approx(expected.pop("probabilities"),abs=1e-6)
    assert item["confidence"]==item["probabilities"][item["prediction"]]
    for k,v in expected.items():
        assert item[k]==v


@pytest.mark.parametrize("change,reason",[
    (lambda x:x.update(state="WARMUP"),"WARMUP"),
    (lambda x:x.update(state="ERROR"),"NOT_READY"),
    (lambda x:x["pointTimestamps"].__setitem__(27,x["pointTimestamps"][26]),"GAP_OR_ORDER"),
    (lambda x:x.pop("pointTimestamps"),"INVALID_TIMESTAMPS"),
    (lambda x:x["pointSymbols"].__setitem__(3,"OTHER"),"UNCONFIRMED_SYMBOL"),
    (lambda x:x["features"].pop(),"INVALID_SHAPE_OR_TYPE"),
    (lambda x:x["features"][5].append(99),"INVALID_SHAPE_OR_TYPE"),
    (lambda x:x["features"][1].__setitem__(0,"1"),"INVALID_SHAPE_OR_TYPE"),
    (lambda x:x["features"][0].__setitem__(2,0),"INVALID_VALUES"),
    (lambda x:x["features"][12].__setitem__(0,float("nan")),"INVALID_VALUES"),
    (lambda x:x["features"][2].__setitem__(5,-1),"INVALID_VALUES"),
    (lambda x:x.update(windowEndTimestamp=0),"GAP_OR_ORDER")])
def test_bad_windows(change,reason,payload,engine):
    change(payload["items"][0])
    r=engine.process(payload)["items"][0]
    assert r["status"]=="NO_SIGNAL" and r["prediction"] is None and r["reason"]==reason


def test_envelope_and_freshness(payload,engine):
    def reason(**override):
        return engine.process({**payload,**override})["items"][0]["reason"]
    assert reason(items=[])=="NO_DATA"
    assert reason(timeframe="5m")=="INVALID_ENVELOPE"
    assert reason(featureColumns=payload["featureColumns"][::-1])=="INVALID_ENVELOPE"
    assert reason(generatedAt=payload["generatedAt"]-STEP)=="UNCLOSED_OR_FUTURE"
    assert reason(generatedAt=payload["generatedAt"]+1)=="UNCLOSED_OR_FUTURE"
    engine.clock=lambda:payload["generatedAt"]+2*STEP
    assert reason()=="STALE"


def test_replay_after_restart_and_concurrent_duplicate(engine,payload):
    with ThreadPoolExecutor(max_workers=2) as pool:
        r=list(pool.map(engine.process,[payload,payload]))
    assert sorted(e["items"][0]["status"] for e in r)==["NO_SIGNAL","OK"]
    restarted=Engine(engine.db,clock=engine.clock)
    assert restarted.process(payload)["items"][0]["reason"]=="DUPLICATE"


def test_version_and_absent_artifact(tmp_path,payload):
    with TestClient(create_app(Engine(tmp_path/"db",release=tmp_path))) as api:
        assert api.get("/health").status_code==200
        assert api.get("/ready").status_code==503
        resp=api.post("/v1/direction",json=payload)
        assert resp.status_code==503 and resp.json()["items"][0]["prediction"] is None
        assert api.post("/v1/direction",content=b"{").status_code==422
    models=("direction-1m-v1.joblib","direction-1m-v2.joblib","direction-1m-v2-flat.joblib")
    if not all((ROOT/"artifacts"/name).is_file() for name in models):
        return
    for folder in ("artifacts","manifests"):
        copytree(ROOT/folder,tmp_path/folder)
    schema=tmp_path/"manifests/v2/feature-schema.json"
    schema.write_text("{}")
    assert not Engine(tmp_path/"db",release=tmp_path,variant="v2").ready


def test_model_exception(payload,engine,monkeypatch):
    def fail(*args):
        raise ValueError("unavailable")
    monkeypatch.setattr("src.infer.predict_windows",fail)
    assert engine.process(payload)["items"][0]["reason"]=="INFERENCE_OR_STATE_ERROR"


@pytest.mark.parametrize("statuses,attempts", [([503,200],2),([None,503,200],3),([400],1),([503]*3,3)])
def test_retry_and_idempotency(payload,engine,statuses,attempts):
    calls=[]
    def handler(req):
        calls.append(req.headers["Idempotency-Key"])
        s=statuses[len(calls)-1]
        if s is None:
            raise httpx.ConnectError("fixture",request=req)
        return httpx.Response(s)
    response=engine.process(payload)
    with httpx.Client(transport=httpx.MockTransport(handler),base_url="https://receiver.invalid") as client:
        if statuses[-1]==200:
            assert deliver(client,response,sleep=lambda _:None)==1
        else:
            with pytest.raises(httpx.HTTPStatusError):
                deliver(client,response,sleep=lambda _:None)
        assert len(calls)==attempts and len(set(calls))==1
