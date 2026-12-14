from shutil import copytree

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.common import ROOT, CACHE, MAN, LABELS, read_json
from src.data.prepare import load as load_split
from src.demo import demo
from src.features import build as base_build
from src.infer import Engine
from src.metrics import adjacent
from src.predict import probabilities
from src.service.app import create_app
from src.v2.classifier import TwoStage, components, decide, predict_windows, smooth
from src.v2.data import design, positions
from src.v2.features import NAMES, build
from src.v2.release import load


def window():
    return np.array(read_json(ROOT/"fixtures/ready.json")["items"][0]["features"])


def test_rd_feature_definitions():
    a = window()
    x = build(a[None])[0]
    assert x.shape == (45,) and len(set(NAMES)) == 45
    np.testing.assert_array_equal(x[:27], base_build(a[None])[0])
    r = a[:, 0]
    p = np.log(a[:, 4])
    rdvol = np.std(np.diff(r[-31:]))
    sigma = max(1e-5, np.std(np.diff(p[-31:])))
    np.testing.assert_allclose(x[27:29], [rdvol, rdvol / (100*sigma)], rtol=2e-6)
    for h in (3, 10, 30, 60):
        dr, dp = r[-1]-r[-1-h], p[-1]-p[-1-h]
        z = dr / ((rdvol + 1e-6)*np.sqrt(h))
        want = [z, z-dp/(np.sqrt(h)*sigma), (dr/100-dp)/(np.sqrt(h)*sigma)]
        i = NAMES.index(f"rd_change_z_{h}")
        np.testing.assert_allclose(x[i:i+3], want, rtol=3e-6, atol=1e-6)
    for h in (5, 15, 30, 60):
        want = ((r[-1]-r[-h:].mean())/100-(p[-1]-p[-h:].mean()))/(np.sqrt(h)*sigma)
        assert x[NAMES.index(f"rd_price_mean_gap_{h}")] == pytest.approx(want, abs=1e-5)


def test_constant_prices_and_rd():
    a = np.ones((3, 64, 6))
    result = build(a)
    assert np.isfinite(result).all() and (result[:, 27:] == 0).all()


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_no_future_or_out_of_view_features(lag):
    a = window()
    b = a.copy()
    b[-lag:] = 99999
    np.testing.assert_array_equal(build(a[None], lag), build(b[None], lag))
    c = np.vstack([np.ones((lag,6)),a[:-lag]])
    np.testing.assert_array_equal(build(a[None], lag), build(c[None]))


def test_binary_training_populations(monkeypatch):
    labels = np.array([-1, 0, 1, 0, 1, 0])
    x = np.arange(6*45).reshape(6,45)
    calls = []

    class Recorder:
        def fit(self, x, y):
            calls.append((x.copy(), y.copy()))
            return self

    monkeypatch.setattr("src.v2.classifier.estimator", lambda **kwargs: Recorder())
    TwoStage().fit(x, labels)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], x)
    np.testing.assert_array_equal(calls[0][1], [1,0,1,0,1,0])
    np.testing.assert_array_equal(calls[1][0], x[[0,2,4]])
    np.testing.assert_array_equal(calls[1][1], [0,1,1])


def test_conditional_probabilities_and_thresholds():
    class Fixed:
        def __init__(self, value):
            self.value = np.array(value, dtype=float)

        def predict_proba(self, x):
            return np.column_stack((1-self.value, self.value))

    model = TwoStage()
    model.movement = Fixed([0, .1, .6, .7, .8])
    model.direction = Fixed([1, 0, .5, .2, .9])
    p = model.predict_proba(np.zeros((5,45)))
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_allclose(p[-1], [.08,.2,.72])
    move, up = components(p)
    assert up[0] == .5
    np.testing.assert_array_equal(decide(move, up, .35, .7), [0,0,0,-1,1])
    assert decide(np.array([.4]), np.array([.75]), .4, .75)[0] == 1
    assert decide(np.array([.9]), np.array([.5]), .4, .5)[0] == 0


def test_lag_indices_reset_for_gaps_and_symbols():
    d = np.array([(1,0),(1,60000),(1,180000),(2,240000)],
                 dtype=[("instrument","i4"),("t","i8")])
    np.testing.assert_array_equal(positions(d, True), [3,4,8,12])
    with pytest.raises(ValueError):
        smooth(np.zeros((1,3)), np.array([0]), [.6,.4])


@pytest.mark.parametrize("variant", ["v2", "flat"])
def test_scored_service(variant):
    bundle, meta = load(variant, ROOT)
    out = demo(variant=variant)
    assert out["modelVersion"] == meta["model_version"]
    r = out["items"][0]
    klass, p = predict_windows(bundle, window()[None])
    assert r["prediction"] == LABELS[klass[0]+1]
    assert r["probabilities"] == pytest.approx(dict(zip(LABELS,p[0])))
    if variant == "v2":
        move, up = components(p)
        assert r["stages"]["movementProbability"] == pytest.approx(move[0])
        assert r["stages"]["upGivenMovement"] == pytest.approx(up[0])
        assert bundle["model"].train_counts_ == meta["stages"]
        assert meta["stages"]["direction"] == meta["train_counts"][0]+meta["train_counts"][2]


def test_variant_isolation_and_no_silent_fallback(tmp_path):
    payload = read_json(ROOT/"fixtures/ready.json")
    db = tmp_path/"state.db"
    ids = set()
    for variant in ("v1","v2","flat"):
        engine = Engine(db, variant=variant, clock=lambda:payload["generatedAt"])
        r = engine.process(payload)["items"][0]
        assert r["status"] == "OK"
        ids.add(r["processingId"])
    assert len(ids) == 3
    assert not Engine(db, variant="unknown").ready
    copytree(ROOT/"manifests",tmp_path/"manifests")
    copytree(ROOT/"artifacts",tmp_path/"artifacts")
    (tmp_path/"artifacts/direction-1m-v2.joblib").write_bytes(b"corrupted")
    with TestClient(create_app(Engine(db,release=tmp_path,variant="v2"))) as api:
        assert api.get("/ready").status_code == 503
        resp = api.post("/v1/direction", json=payload)
        assert resp.status_code == 503
        assert resp.json()["items"][0]["prediction"] is None
    assert Engine(db,release=tmp_path,variant="v1").ready


@pytest.mark.skipif(not (CACHE/"validation.bin").exists(),reason="requires historical cache")
def test_online_offline_equivalence_on_both_sides_of_boundaries():
    d = load_split("validation")
    symbols = read_json(MAN/"dataset-manifest.json")["symbols"]
    bounds = np.flatnonzero(~adjacent(d))+1
    rows = d[np.unique(np.concatenate([np.arange(i-2,i+4) for i in bounds[:6]]))]
    x, pos = design(rows)
    windows = []
    for row in rows:
        with np.load(CACHE/"series"/(symbols[row["instrument"]]+".npz")) as z:
            i = np.searchsorted(z["timestamp"],row["t"])
            windows.append(z["data"][i-63:i+1])
    for lag in (0,1,2,3):
        np.testing.assert_array_equal(x[pos-lag], build(windows, lag))
    for variant in ("flat","v2"):
        bundle, _ = load(variant, ROOT)
        offline = smooth(probabilities(bundle["model"],x),pos,bundle["weights"])
        cls, online = predict_windows(bundle, windows)
        np.testing.assert_allclose(online, offline, atol=1e-12,rtol=0)
        np.testing.assert_array_equal(cls,decide(*components(offline),**bundle["policy"]))


@pytest.mark.parametrize("slope,expected", [(-.1, -1), (0., 0), (.1, 1)])
def test_end_to_end_signed_examples(slope, expected, tmp_path):
    payload = read_json(ROOT/"fixtures/ready.json")
    for i, row in enumerate(payload["items"][0]["features"][-24:], start=1):
        row[0] += i * slope
    clock = lambda: payload["generatedAt"]
    engine = Engine(tmp_path/"db", variant="v2", clock=clock)
    with TestClient(create_app(engine)) as api:
        item = api.post("/v1/direction", json=payload).json()["items"][0]
    assert item["code"] == expected
    assert item["prediction"] == LABELS[expected+1]
    stage = item["stages"]
    assert bool(expected) == (stage["movementPassed"] and stage["directionPassed"])
    assert item["confidence"] == item["probabilities"][item["prediction"]]
    joint = stage["movementProbability"] * stage["upGivenMovement"]
    assert joint == pytest.approx(item["probabilities"]["BUY_HOLD"])


def test_frozen_results_use_same_windows_and_validation_choices():
    val = read_json(ROOT/"reports/v2/validation.json")
    result = read_json(ROOT/"reports/v2/comparison.json")
    v1 = read_json(ROOT/"reports/test.json")
    assert result["results"]["v1"]["confusion_matrix"] == v1["results"]["model"]["confusion_matrix"]
    for variant in ("v2","flat"):
        bundle, meta = load(variant, ROOT, verify_training=True)
        assert meta["model_version"] == result["versions"][variant]
        selected = val["models"][variant]["selected"]
        assert selected["policy"] == bundle["policy"] and selected["weights"] == bundle["weights"]
        scores = result["results"][variant]
        assert scores["n"] == result["n"] == v1["results"]["model"]["n"]
        cm = np.asarray(scores["confusion_matrix"])
        assert np.trace(cm)/cm.sum() == pytest.approx(scores["accuracy"])
        pooled = sum(np.asarray(day[variant]["confusion_matrix"]) for day in result["days"].values())
        np.testing.assert_array_equal(cm, pooled)
        assert 0 < scores["stages"]["movement"]["support"] < scores["n"]
