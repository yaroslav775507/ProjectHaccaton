from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from dashboard.backend import live
from dashboard.backend.app import app
from dashboard.backend.models import available
from src.common import ROOT, STEP, read_json
from src.window_contract import CONTRACT, RD_VERSION, generated_ms


def sample():
    data = read_json(ROOT/"fixtures/ready.json")
    item = data["items"][0]
    times = item.pop("pointTimestamps")
    item.pop("pointSymbols")
    item.update(symbol="DEMO", pointsCollected=64, expectedPoints=64,
                rdProvenance=[dict(observationMode="observed", rdVersion=RD_VERSION,
                                   availableAt=t+STEP+20000) for t in times])
    data.update(contractVersion=CONTRACT, generatedAt=datetime.fromtimestamp(
        (times[-1]+STEP+30000)/1000, timezone.utc).isoformat())
    data["items"].append(dict(symbol="WAIT", state="WARMUP"))
    return data


@pytest.fixture
def feed(monkeypatch):
    data = sample()
    monkeypatch.setattr(live, "_snapshot", None)
    monkeypatch.setattr(live, "now_ms", lambda: generated_ms(data["generatedAt"]))
    monkeypatch.setattr(live.source, "fetch_windows", lambda: data)
    monkeypatch.setenv("MS_MAX_AGE_MS", "90000")
    return data


origin = "http://127.0.0.1:8011"
client = TestClient(app, base_url=origin, headers={"origin": origin, "x-dashboard": "live"})


@pytest.mark.parametrize("key", ["v1", "flat", "v2"])
def test_ready(feed, key, monkeypatch):
    if not available(key):
        pytest.skip("requires local weights")
    result = client.post("/api/live", params={"key": key}).json()
    assert result["symbol"] == "DEMO" and len(result["bars"]) == 64
    assert result["row"][0] in (-1, 0, 1) and sum(result["row"][1:]) == pytest.approx(1)
    assert result["ttl"] == 60000
    monkeypatch.setattr(live.source, "fetch_windows", lambda: pytest.fail("extra fetch"))
    assert client.post("/api/live?symbol=WAIT").json()["reason"] == "WARMUP"


@pytest.mark.parametrize("case,reason", [
    ("gap", "GAP_OR_ORDER"), ("stale", "STALE"), ("duplicate", "DUPLICATE"),
    ("bad", "INVALID_VALUES"), ("empty", "NO_DATA"), ("rd", "MISSING_RD_PROVENANCE")])
def test_no_forecast(feed, case, reason, monkeypatch):
    item = feed["items"][0]
    if case == "gap":
        item["windowStartTimestamp"] += STEP
    elif case == "stale":
        monkeypatch.setattr(live, "now_ms", lambda: generated_ms(feed["generatedAt"])+120000)
    elif case == "duplicate":
        feed["items"].append(item)
    elif case == "bad":
        item["features"][0][3] = -1
    elif case == "rd":
        item.pop("rdProvenance")
    else:
        feed["items"] = []
    out = client.post("/api/live?symbol=DEMO").json()
    assert out["reason"] == reason and "row" not in out and "bars" not in out


def test_access(feed, monkeypatch):
    def missing():
        raise live.source.SourceError("CREDENTIALS_UNAVAILABLE")
    monkeypatch.setattr(live.source, "fetch_windows", missing)
    assert client.get("/api/catalog").status_code == 200
    assert client.post("/api/live", headers={"origin": "https://other.invalid"}).status_code == 403
    assert client.post("/api/live?key=unknown").status_code == 400
    assert "MS_API_USERNAME" in client.post("/api/live").json()["detail"]


def test_bad_contract(feed):
    feed["featureColumns"] = []
    assert client.post("/api/live").status_code == 502


def test_catalog_checks_local_configuration_only(monkeypatch, tmp_path):
    source = live.source
    monkeypatch.setattr(source, "AUTH_FILE", tmp_path/".env")
    monkeypatch.setattr(source, "fetch_windows", lambda: pytest.fail("unexpected API request"))
    monkeypatch.delenv(source.USER_KEY, raising=False)
    monkeypatch.delenv(source.PASSWORD_KEY, raising=False)
    assert client.get("/api/catalog").json()["liveConfigured"] is False
    monkeypatch.setenv(source.USER_KEY, "demo-user")
    assert client.get("/api/catalog").json()["liveConfigured"] is False
    monkeypatch.setenv(source.PASSWORD_KEY, "demo-password")
    response = client.get("/api/catalog")
    assert response.json()["liveConfigured"] is True
    assert "demo-password" not in response.text and "demo-user" not in response.text
