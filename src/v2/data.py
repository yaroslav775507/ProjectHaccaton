"""Rebuild views from the original audit cache. No changes to v1 data or labels."""
import numpy as np

from src.common import CACHE, MAN, L, STEP, read_json, sha
from src.data.prepare import load
from src.features import NAMES as BASE_NAMES
from src.metrics import adjacent
from src.v2.features import NAMES, build


def positions(d, history):
    """Reserve three earlier views at the start of every contiguous run."""
    pos = np.arange(len(d))
    if history:
        pos += 3 * np.cumsum(np.r_[True, ~adjacent(d)])
    return pos


def design(d, history=True):
    """Return one feature matrix and the indexes for the actual labeled rows.

    For consecutive rows the previous views coincide exactly. At gaps and split
    boundaries, reconstruct all three previous views from the first valid window.
    Training is subsampled, so it only uses the current feature vector.
    """
    dataset = read_json(MAN / "dataset-manifest.json")
    pos = positions(d, history)
    x = np.empty((pos[-1] + 1, len(NAMES)), dtype="float32")
    starts = np.r_[True, np.diff(pos) > 1]
    cuts = np.r_[0, np.flatnonzero(np.diff(d["instrument"])) + 1, len(d)]
    for left, right in zip(cuts[:-1], cuts[1:]):
        symbol = dataset["symbols"][d["instrument"][left]]
        path = CACHE / "series" / (symbol + ".npz")
        if sha(path) != dataset["series_sha256"][symbol]:
            raise ValueError(f"{symbol}: source cache changed")
        with np.load(path) as arr:
            ts, data = arr["timestamp"], arr["data"]
        for i in range(left, right, 4096):
            ix = slice(i, min(i + 4096, right))
            t = d["t"][ix]
            end = np.searchsorted(ts, t)
            if (end < L - 1).any() or (end >= len(ts)).any():
                raise ValueError("missing window")
            indices = end[:, None] + np.arange(1 - L, 1)
            if not np.array_equal(ts[end], t) or (np.diff(ts[indices], axis=1) != STEP).any():
                raise ValueError("timestamp mismatch or gap")
            windows = data[indices]
            current = build(windows)
            if not np.array_equal(current[:, :len(BASE_NAMES)], d["x"][ix]):
                raise ValueError("v1/v2 row mismatch")
            x[pos[ix]] = current
            first = starts[ix]
            if history and first.any():
                for lag in (1, 2, 3):
                    x[pos[ix][first] - lag] = build(windows[first], lag)
    return x, pos


def split(name):
    d = load(name)
    x, pos = design(d, history=name != "train")
    return d, x, pos
