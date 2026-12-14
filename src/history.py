"""Reuse identical overlapping views, computing boundary views from actual input data."""
import numpy as np
from src.common import MAN, CACHE, L, STEP, read_json
from src.predict import probabilities
from src.features import build


def lagged(d, model, size, columns=slice(None)):
    p = probabilities(model, d["x"][:, columns])
    history = [p]
    if size == 1:
        return history
    # Compare index and actual timestamps, never carry probabilities over a gap.
    symbols = read_json(MAN/"dataset-manifest.json")["symbols"]
    missing = {}
    for lag in range(1, size):
        shifted = np.roll(p,lag,axis=0)
        valid = ((d["instrument"][lag:]==d["instrument"][:-lag]) &
                 (d["t"][lag:]-d["t"][:-lag]==lag*STEP))
        for idx in np.r_[np.arange(lag),np.flatnonzero(~valid)+lag]:
            missing.setdefault(d["instrument"][idx], []).append((lag,idx))
        history.append(shifted)
    batches = [[] for _ in history]
    for sid, pairs in missing.items():
        with np.load(CACHE/"series"/(symbols[sid]+".npz")) as z:
            ts, a = z["timestamp"],z["data"]
        for lag, idx in pairs:
            i = np.searchsorted(ts,d["t"][idx])
            if ts[i]!=d["t"][idx] or i<L-1 or ts[i]-ts[i-L+1]!=(L-1)*STEP:
                raise ValueError("gap in input")
            batches[lag].append((idx,a[i-L+1:i+1].copy()))
    for lag, batch in enumerate(batches):
        if not batch:
            continue
        indexes, windows = zip(*batch)
        history[lag][list(indexes)] = probabilities(model,build(windows, lag)[:, columns])
    return history
