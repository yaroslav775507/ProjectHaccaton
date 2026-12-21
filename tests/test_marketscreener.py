"""Synthetic input only. These tests never access the live account or the network."""
import base64
import json
from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from src.common import ROOT, STEP, read_json
from src.infer import Engine
from src.service.app import create_app
from src.transport import marketscreener as source
from src.window_contract import CONTRACT, RD_VERSION, generated_ms


@pytest.fixture(autouse=True)
def isolate_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv(source.USER_KEY, raising=False)
    monkeypatch.delenv(source.PASSWORD_KEY, raising=False)
    monkeypatch.setattr(source, "AUTH_FILE", tmp_path/".env")


@pytest.fixture
def native():
    fixture = read_json(ROOT/"fixtures/ready.json")
    item = fixture["items"][0]
    times = item.pop("pointTimestamps")
    item.pop("pointSymbols")
    item["pointsCollected"] = item.pop("pointCount")
    item["expectedPoints"] = 64
    item["rdProvenance"] = [
        {"observationMode":"observed", "rdVersion":RD_VERSION, "availableAt":t + STEP + 20_000,
         "receivedAt":t + STEP + 10_000, "computedAt":t + STEP + 15_000}
        for t in times
    ]
    generated = datetime.fromtimestamp((times[-1]+STEP+30_000)/1000, tz=timezone.utc)
    fixture.update(contractVersion=CONTRACT, generatedAt=generated.isoformat().replace("+00:00", "Z"))
    fixture["items"].append(dict(symbol="DEMO2", state="WARMUP", reason="gap_detected",
                                 pointsCollected=64, expectedPoints=64,
                                 windowStartTimestamp=None, windowEndTimestamp=None))
    return fixture


@pytest.fixture
def engine(tmp_path, native):
    now = generated_ms(native["generatedAt"])
    return Engine(tmp_path/"local.db", clock=lambda:now, variant="v2")


def test_iso_utc_conversion():
    assert generated_ms("2026-12-18T16:32:43.572Z") == 1797611563572
    assert generated_ms("2026-12-18T19:32:43.572+03:00") == 1797611563572
    assert generated_ms("2026-12-18T16:32:43") is None
    assert generated_ms("bad") is None
    assert generated_ms(0) is None


def test_replay_preserves_input_and_legacy_predictions(engine, native, tmp_path):
    before = json.dumps(native)
    result = engine.process(native)
    assert result["mode"] == "shadow" and result["sourceWindowCount"] == 2
    ready, warmup = result["items"]
    internal = read_json(ROOT/"fixtures/ready.json")
    ref = Engine(tmp_path/"ref.db", clock=engine.clock, variant="v2").process(internal)["items"][0]
    assert ready["status"] == "OK" and ready["ageMs"] == 30_000
    assert ready["probabilities"] == ref["probabilities"]
    assert ready["processingId"] == ref["processingId"]
    assert warmup["reason"] == "WARMUP" and warmup["sourceReason"] == "gap_detected"
    assert warmup["prediction"] is None
    assert engine.process(native)["items"][0]["reason"] == "DUPLICATE"
    assert before == json.dumps(native)


@pytest.mark.parametrize("reason,change", [
    ("INCOMPLETE_WINDOW", lambda x:x.update(pointsCollected=63)),
    ("INCOMPLETE_WINDOW", lambda x:x.update(expectedPoints=65)),
    ("SOURCE_REPORTED_ISSUE", lambda x:x.update(reason="gap_detected")),
    ("MISSING_RD_PROVENANCE", lambda x:x.pop("rdProvenance")),
    ("MISSING_RD_PROVENANCE", lambda x:x["rdProvenance"].pop()),
    ("RD_NOT_OBSERVED", lambda x:x["rdProvenance"][4].update(observationMode="filled")),
    ("RD_VERSION_MISMATCH", lambda x:x["rdProvenance"][7].update(rdVersion="other")),
    ("RD_PUBLICATION_GAP", lambda x:x["rdProvenance"].__setitem__(1,x["rdProvenance"][0])),
    ("RD_PUBLICATION_GAP", lambda x:x["rdProvenance"][3].update(
        availableAt=x["rdProvenance"][3]["availableAt"]+STEP)),
    ("RD_NOT_AVAILABLE", lambda x:x["rdProvenance"][-1].update(
        availableAt=x["rdProvenance"][-1]["availableAt"]+20_000)),
    ("RD_TIMING_INVALID", lambda x:x["rdProvenance"][2].pop("computedAt")),
    ("RD_TIMING_INVALID", lambda x:x["rdProvenance"][5].update(
        receivedAt=x["rdProvenance"][5]["availableAt"]+1)),
    ("INVALID_TIMESTAMPS", lambda x:x.update(windowStartTimestamp=None)),
    ("GAP_OR_ORDER", lambda x:x.update(windowStartTimestamp=x["windowStartTimestamp"]-STEP)),
    ("GAP_OR_ORDER", lambda x:x.update(pointTimestamps=[0]*64)),
    ("UNCONFIRMED_SYMBOL", lambda x:x.update(pointSymbols=["OTHER"]*64)),
    ("INVALID_VALUES", lambda x:x["features"][5].__setitem__(0, float("nan"))),
    ("INVALID_SHAPE_OR_TYPE", lambda x:x["features"].pop()),
])
def test_bad_native_point_never_predicts(engine, native, reason, change):
    change(native["items"][0])
    out = engine.process(native)["items"][0]
    assert out["status"] == "NO_SIGNAL" and out["reason"] == reason
    assert out["prediction"] is None and "processingId" not in out


def test_stale_empty_and_untrusted_inputs(engine, native):
    def reason(**overrides):
        return engine.process({**native, **overrides})["items"][0]["reason"]
    assert reason(items=[]) == "NO_DATA"
    assert reason(generatedAt="invalid") == "INVALID_ENVELOPE"
    assert reason(contractVersion="unsupported") == "SOURCE_CONTRACT_MISMATCH"
    assert reason(featureColumns=native["featureColumns"][::-1]) == "INVALID_ENVELOPE"
    t = engine.clock()
    engine.clock = lambda:t-1
    assert reason() == "UNCLOSED_OR_FUTURE"
    engine.clock = lambda:t+2*STEP
    assert reason() == "STALE"


def test_client_credentials_and_fixed_destination(native, monkeypatch):
    file = source.AUTH_FILE
    file.write_text("MS_API_USERNAME=demo\nMS_API_PASSWORD=a_?=.-!#\n")
    file.chmod(0o600)
    urls = []

    def handler(req):
        assert req.method == "GET"
        assert req.url.host == "ms.2eng.ru" and req.url.scheme == "https"
        assert req.url.path == "/api/ml/ds/feature-windows"
        assert req.url.params["contractVersion"] == CONTRACT
        assert req.url.params["lookbackSteps"] == "64"
        assert req.url.params["readyOnly"] == ("false" if not urls else "true")
        assert "demo" not in str(req.url)
        credentials = b"demo:a_?=.-!#" if not urls else b"override:another"
        assert req.headers["authorization"] == "Basic " + base64.b64encode(credentials).decode()
        urls.append(req.url)
        return httpx.Response(200, json=native)

    assert source.fetch_windows(transport=httpx.MockTransport(handler)) == native
    monkeypatch.setenv(source.USER_KEY, "override")
    monkeypatch.setenv(source.PASSWORD_KEY, "another")
    assert source.fetch_windows(True, transport=httpx.MockTransport(handler)) == native
    assert len(urls) == 2


def test_auth_config_fails_closed(monkeypatch):
    with pytest.raises(source.SourceError, match="CREDENTIALS_UNAVAILABLE"):
        source.fetch_windows()
    source.AUTH_FILE.write_text("MS_API_USERNAME=user\nMS_API_PASSWORD=fake\n")
    source.AUTH_FILE.chmod(0o600)
    monkeypatch.setenv(source.USER_KEY, "partial")
    with pytest.raises(source.SourceError, match="CREDENTIALS_UNAVAILABLE"):
        source.fetch_windows()


@pytest.mark.parametrize("statuses,attempts", [
    ([401],1), ([429],1), ([302],1), ([403],1), ([503,502,200],3),
    ([None,200],2), ([500,500,500],3)
])
def test_transport_retries_without_redirect_or_secret_log(monkeypatch, native, statuses, attempts, caplog):
    monkeypatch.setenv(source.USER_KEY, "demo-user")
    monkeypatch.setenv(source.PASSWORD_KEY, "test-password")
    calls, delays = [], []

    def handler(req):
        calls.append(req.url.host)
        status = statuses[len(calls)-1]
        if status is None:
            raise httpx.ReadTimeout("test-password")
        if status == 200:
            return httpx.Response(200, json=native)
        return httpx.Response(status, headers={"location":"https://other.invalid"}, text="test-password")

    def get():
        return source.fetch_windows(transport=httpx.MockTransport(handler), sleep=delays.append)

    if statuses[-1] == 200:
        assert get() == native
    else:
        with pytest.raises(source.SourceError) as exc:
            get()
        assert "test-password" not in str(exc.value)
        assert exc.value.status == statuses[-1]
    assert calls == ["ms.2eng.ru"]*attempts
    assert delays == [.5,1.0][:attempts-1]
    assert "test-password" not in caplog.text


@pytest.mark.parametrize("body,expected", [
    (b"{", "SOURCE_INVALID_JSON"), (b"[]", "SOURCE_CONTRACT_MISMATCH"),
    (b'{"contractVersion":"v9"}', "SOURCE_CONTRACT_MISMATCH")
])
def test_invalid_upstream_contract(monkeypatch, body, expected):
    monkeypatch.setenv(source.USER_KEY,"demo")
    monkeypatch.setenv(source.PASSWORD_KEY,"demo")
    def reply(_):
        return httpx.Response(200, content=body,headers={"content-type":"application/json"})
    with pytest.raises(source.SourceError, match=expected):
        source.fetch_windows(transport=httpx.MockTransport(reply))


def test_api_on_demand_and_upstream_failure(native, engine, monkeypatch):
    calls = []
    def fetch(only_ready):
        calls.append(only_ready)
        if only_ready:
            raise source.SourceError("SOURCE_AUTH_FAILED",401)
        return native

    monkeypatch.setattr("src.live.fetch_windows",fetch)
    with TestClient(create_app(engine), client=("127.0.0.1",4321)) as api:
        assert not calls
        r = api.post("/v1/direction/live")
        assert r.status_code == 200 and r.json()["items"][0]["status"] == "OK"
        err = api.post("/v1/direction/live?readyOnly=true")
        assert err.status_code == 502 and err.json()["upstreamStatus"] == 401
        assert err.json()["status"] == "NO_SIGNAL"
        assert api.post("/v1/direction", json=native).json()["items"][0]["reason"] == "DUPLICATE"
        assert api.post("/v1/direction/live",headers={"Sec-Fetch-Site":"cross-site"}).status_code == 403
    with TestClient(create_app(engine), client=("192.0.2.1",4321)) as api:
        assert api.post("/v1/direction/live").status_code == 403
    assert calls == [False, True]


def test_optional_rd_timing_fields_remain_compatible(engine, native):
    for event in native["items"][0]["rdProvenance"]:
        event.pop("receivedAt")
        event.pop("computedAt")
    assert engine.process(native)["items"][0]["status"] == "OK"


def test_health_endpoints_use_fixed_https_paths(monkeypatch):
    monkeypatch.setenv(source.USER_KEY, "demo")
    monkeypatch.setenv(source.PASSWORD_KEY, "demo")
    seen = []

    def handler(req):
        seen.append(req.url.path)
        assert req.url.host == "ms.2eng.ru" and req.url.scheme == "https"
        if req.url.path == "/api/ml/ds/health":
            return httpx.Response(200, json={"api":"ok", "completedDaysCount":0})
        if req.url.path == "/api/ml/ds/feature-windows/health":
            return httpx.Response(200, json={"api":"ok", "summary":{"readyCount":1}})
        return httpx.Response(404, json={"api":"missing"})

    transport = httpx.MockTransport(handler)
    assert source.fetch_dataset_health(transport=transport)["completedDaysCount"] == 0
    assert source.fetch_windows_health(transport=transport)["summary"]["readyCount"] == 1
    assert seen == ["/api/ml/ds/health", "/api/ml/ds/feature-windows/health"]
    with pytest.raises(source.SourceError, match="SOURCE_UNHEALTHY"):
        source.fetch_dataset_health(transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"api":"degraded"})))


def test_live_handoff_sends_once_and_rejects_duplicate(engine, native):
    from src.live import handoff, mock_receiver
    client, received = mock_receiver()
    with client:
        out = handoff(engine, native, client, sleep=lambda _: None)
    assert out["sent"] == 1 and out["duplicates"] == 0
    assert out["first"]["items"][0]["status"] == "OK"
    assert out["second"]["items"][0]["reason"] == "DUPLICATE"
    body = received[0]["items"][0]
    assert len(received) == 1
    assert body["processingId"] == out["first"]["items"][0]["processingId"]
    assert body["windowEndTimestamp"] == native["items"][0]["windowEndTimestamp"]
    assert body["prediction"] in ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")
    assert body["confidence"] == body["probabilities"][body["prediction"]]


def test_live_smoke_inspects_mocked_api(engine, native, monkeypatch):
    from deployment.live_smoke import run
    monkeypatch.setenv(source.USER_KEY, "demo")
    monkeypatch.setenv(source.PASSWORD_KEY, "demo")

    def handler(req):
        if req.url.path == "/api/ml/ds/health":
            return httpx.Response(200, json={"api":"ok", "datasetProdDirExists":False,
                                             "completedDaysCount":0})
        if req.url.path == "/api/ml/ds/feature-windows/health":
            return httpx.Response(200, json={"api":"ok", "summary":{"readyCount":1}})
        ready_only = req.url.params.get("readyOnly") == "true"
        payload = json.loads(json.dumps(native))
        if ready_only:
            payload["items"] = [item for item in payload["items"] if item.get("state") == "READY"]
        return httpx.Response(200, json=payload)

    report = run(transport=httpx.MockTransport(handler), engine=engine,
                 now=engine.clock())
    assert report["datasetHealth"]["completedDaysCount"] == 0
    assert report["inspection"]["readyCount"] == 1
    assert report["inspection"]["invalidReady"] == []
    assert report["readyOnly"]["itemCount"] == 1
    assert report["modelReady"] is True
    assert report["handoff"]["sent"] == 1
    assert report["handoff"]["duplicates"] == 0
    assert report["handoff"]["received"] == 1
