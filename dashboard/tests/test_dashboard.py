import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.common import CACHE, H, L, STEP, ms
from dashboard.backend.app import app, build_day, day, predictions
from dashboard.backend.models import MODELS, available, load_variant, predict
from src.infer import predict_windows


def test_split_edges_and_missing_candles():
    date = "2026-10-22"
    ticks = np.r_[np.arange(-100, 100), np.arange(101, 200)]
    ts = ms(date) + ticks * STEP
    data = np.tile([0., 1., 1., 1., 1., 1.], (len(ts), 1))
    data[:, 4] = np.exp(.002 * np.arange(len(ts)))
    book, valid, x = build_day(ts, data, date)
    assert valid[0] == L-1
    assert x.shape == (len(valid), L, 6)
    for i, index in enumerate(valid):
        assert x[i, -1, 4] == book["bars"][index][4]
    assert not set(range(100, 100 + L-1)).intersection(valid)
    assert book["truth"][89] == 1
    assert book["truth"][90:100] == [None] * H
    assert book["truth"][-H:] == [None] * H


def test_dashboard_routes():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/app.js").status_code == 200
        catalog = client.get("/api/catalog").json()
        assert [m["id"] for m in catalog["models"]] == ["v2", "flat", "v1", "rule", "majority"]
        assert client.get("/api/history/unknown/2026-10-27").status_code == 404
        assert client.get("/api/predictions/ZEC/2026-10-27/not-a-model").status_code == 404


def test_baselines_without_weights():
    x = np.ones((3, L, 6))
    x[1, :, 4] = np.exp(np.arange(L) * .002)
    x[2, :, 4] = np.exp(-np.arange(L) * .002)
    for key, expected in (("majority", [0, 0, 0]), ("rule", [0, -1, 1])):
        bundle, _ = load_variant(key)
        y, p = predict(key, bundle, x)
        assert p is None
        assert y.tolist() == expected


@pytest.mark.skipif(not (CACHE/"series/ZEC.npz").exists(), reason="requires prepared ZEC history")
@pytest.mark.parametrize("key", list(MODELS))
def test_replay_uses_real_api_model(key):
    if not available(key):
        pytest.skip("requires " + key + " release")
    data, indices, x = day("ZEC", "2026-10-27")
    response = predictions("ZEC", "2026-10-27", key)
    bundle, meta = load_variant(key)
    assert len(response["predictions"]) == len(data["bars"])
    assert response["version"] == meta["model_version"]
    if key in ("majority", "rule"):
        assert response["predictions"][indices[100]][1:] == [None] * 3
        return
    y, p = predict_windows(bundle, x[100:101])
    item = response["predictions"][indices[100]]
    assert item[0] == y[0]
    np.testing.assert_allclose(item[1:], p[0], atol=1e-6)
