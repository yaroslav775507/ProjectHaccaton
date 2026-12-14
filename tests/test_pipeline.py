from pathlib import Path
import numpy as np
import pytest
from src.common import FIELDS, ROOT, CACHE, MAN, L, STEP, H, bounds, read_json, sha
from src.data import audit
from src.data.prepare import load, segments
from src.features import build
from src.history import lagged
from src.labels import direction
from src.metrics import temporal
from src.model import load_model
from src.predict import classify, predict_windows, blend


def test_barrier_excluded(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,"SOURCE",tmp_path)
    folder=tmp_path/"2026-10-01"
    folder.mkdir()
    path=folder/"DEMO.csv"
    header=",".join(audit.HEADER)+"\n"
    row="1790812800000,DEMO,1,100,102,99,100,55,"
    def get(barrier):
        path.write_text(header+row+barrier+"\n")
        return audit.read_day(path,sha(path))[1]
    np.testing.assert_array_equal(get("-1"),get("anything"))
    path.write_text(header+(row+"0\n")*2)
    with pytest.raises(ValueError):
        audit.read_day(path,sha(path))


def test_labels_noise_persistence_and_horizon():
    history=np.ones((5,L))*100
    future=np.array([[101]*10,[99]*10,[100.01]*10,[100]*9+[105],[102]*9+[100]])
    np.testing.assert_array_equal(direction(history,future),[1,-1,0,0,0])
    with pytest.raises(ValueError):
        direction(history,future[:,:-1])


def test_time_isolation():
    t0,t1=bounds("validation")
    assert t1==bounds("test")[0] and bounds("train")[1]<t0
    times=t1+np.arange(-200,200)*STEP
    times=np.delete(times,100)
    assert list(segments(times,t0,t1))==[(0,100),(100,199)]
    assert list(segments(times,*bounds("test")))==[(199,len(times))]
    for key in ("validation","test"):
        lo,hi=bounds(key)
        for i,j in segments(times,lo,hi):
            ends=times[i+L-1:j-H]
            assert ((ends-(L-1)*STEP>=lo)&(ends+H*STEP<hi)).all()


def test_causality_and_view_reuse():
    a=np.asarray(read_json(ROOT/"fixtures/ready.json")["items"][0]["features"])
    seq=np.vstack([a,a[-10:]])
    saved=build(seq[None,:L])
    seq[L:]=1e8
    np.testing.assert_array_equal(saved,build(seq[None,:L]))
    for lag in (1,2,3):
        np.testing.assert_array_equal(saved,build(seq[None,lag:lag+L],lag))


def test_label_does_not_enter_features():
    # A single price break after the cut changes target but cannot alter inputs.
    seq=np.ones((L+H,6))*100
    f=build(seq[None,:L])
    for change in (-1,1):
        seq[L:,4]=100+change
        assert direction(seq[None,:L,4],seq[None,L:,4])[0]==change
        np.testing.assert_array_equal(build(seq[None,:L]),f)


def test_timing_never_crosses_gaps():
    d=np.zeros(6,dtype=[("t","i8"),("instrument","i4"),("y","i1")])
    d["t"]=[0,STEP,2*STEP,5*STEP,6*STEP,7*STEP]
    d["instrument"][-1]=1
    r=temporal(d,np.array([0,1,0,1,0,1]))
    assert r["short_false_switches"]==1 and r["switches"]==3


def test_uncertain_direction():
    p=np.array([[.4,.2,.4],[.65,.3,.05]])
    np.testing.assert_array_equal(classify(p,[1,1,1],1,.015),[0,-1])


@pytest.mark.skipif(not (CACHE/"test.bin").exists(),reason="requires locally prepared historical windows")
def test_real_windows_equal_online_including_boundaries():
    d=load("test")
    model,_=load_model(ROOT)
    names=read_json(MAN/"dataset-manifest.json")["symbols"]
    boundaries=np.flatnonzero((np.diff(d["instrument"])!=0)|(np.diff(d["t"])!=STEP))+1
    checks=0
    for start in [0,*boundaries[:3],boundaries[-1]]:
        rows=d[start:start+9]
        if len(rows)<4 or (np.diff(rows["t"])!=STEP).any() or np.ptp(rows["instrument"]):
            continue
        with np.load(CACHE/"series"/(names[rows["instrument"][0]]+".npz")) as z:
            p=np.searchsorted(z["timestamp"],rows["t"])
            windows=z["data"][p[:,None]+np.arange(1-L,1)]
        np.testing.assert_array_equal(rows["x"],build(windows))
        _,online=predict_windows(model,windows)
        offline=blend(lagged(rows,model["model"],len(model["weights"])),model["weights"])
        np.testing.assert_allclose(online,offline,rtol=0,atol=1e-12)
        checks+=len(rows)
    assert checks>=9


def test_manifests_and_metrics():
    _,meta=load_model(ROOT)
    m=read_json(ROOT/"reports/test.json")
    assert m["model_sha256"]==meta["sha256"]
    for key in ("train","validation","test"):
        info=read_json(MAN/f"{key}.json")
        assert info["warmup"]+info["no_future"]+info["eligible"]==info["raw_rows"]
        assert info["used"]+info["not_sampled"]==info["eligible"]
    r=m["results"]["model"]
    assert np.sum(r["confusion_matrix"])==sum(day["model"]["n"] for day in m["days"].values())
    assert r["n"]==m["coverage"]["test"]["used"]
