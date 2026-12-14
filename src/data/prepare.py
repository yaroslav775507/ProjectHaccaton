from pathlib import Path
import numpy as np
from src.common import (C, L, H, STEP, CACHE, MAN, LABELS, FIELDS, ROOT, bounds, sha,
                        code_hash, read_json, write_json, builder_hash)
from src.labels import direction
from src.features import build, NAMES

DTYPE = np.dtype([("instrument","<i4"), ("t","<i8"), ("y","i1"), ("x","<f4",(len(NAMES),))])


def segments(ts, start, end):
    """No input bar or future target may cross a split boundary or gap."""
    a, b = np.searchsorted(ts, [start, end])
    cuts = np.r_[a, a+np.flatnonzero(np.diff(ts[a:b]) != STEP)+1, b]
    for i, j in zip(cuts[:-1], cuts[1:]):
        if i < j:
            yield int(i), int(j)


def make_split(split):
    dataset = read_json(MAN/"dataset-manifest.json")
    start, end = bounds(split)
    rng = np.random.default_rng(C["seed"])
    stride = C["train_stride"] if split == "train" else 1
    stats = dict(raw_rows=0, warmup=0, no_future=0, eligible=0, used=0, segments=0)
    target = CACHE/f"{split}.bin"
    with target.with_suffix(".tmp").open("wb") as stream:
        for index, name in enumerate(dataset["symbols"]):
            path = CACHE/"series"/(name+".npz")
            if sha(path) != dataset["series_sha256"][name]:
                raise ValueError(f"{name}: invalid cache, rerun audit")
            with np.load(path) as cached:
                ts, a = cached["timestamp"], cached["data"]
            for i, j in segments(ts, start, end):
                n = j-i
                candidates = max(0, n-L-H+1)
                stats["segments"] += 1
                stats["raw_rows"] += n
                stats["warmup"] += min(n, L-1)
                stats["no_future"] += min(H, max(0, n-L+1))
                stats["eligible"] += candidates
                if not candidates:
                    continue
                ends = np.arange(i+L-1+int(rng.integers(min(stride, candidates))), j-H, stride)
                for k in range(0, len(ends), 4096):
                    t = ends[k:k+4096]
                    batch = np.empty(len(t), dtype=DTYPE)
                    history = a[t[:, None]+np.arange(1-L,1)]
                    future = a[t[:, None]+np.arange(1,H+1), 4]
                    batch["instrument"], batch["t"] = index, ts[t]
                    batch["x"] = build(history)
                    batch["y"] = direction(history[:, :, 4], future)
                    batch.tofile(stream)
                    stats["used"] += len(t)
    if not stats["used"]:
        raise ValueError("no valid windows")
    target.with_suffix(".tmp").replace(target)
    stats["not_sampled"] = stats["eligible"]-stats["used"]
    stats["sha256"] = sha(target)
    stats["dataset_sha256"] = sha(MAN/"dataset-manifest.json")
    stats["pipeline_sha256"] = pipeline_hash()
    write_json(MAN/f"{split}.json", stats)
    print(split, stats, flush=True)


def pipeline_hash():
    return code_hash("src/data/prepare.py", "src/labels/__init__.py",
                     "src/features/__init__.py","src/common.py","configs/experiment.json")


def load(split):
    path = CACHE/f"{split}.bin"
    info = read_json(MAN/f"{split}.json")
    if (info["pipeline_sha256"] != pipeline_hash() or
        info["dataset_sha256"] != sha(MAN/"dataset-manifest.json") or info["sha256"] != sha(path)):
        raise ValueError(f"stale {split}, rerun preparation")
    return np.memmap(path, mode="r", dtype=DTYPE)


def schemas():
    write_json(MAN/"feature-schema.json", dict(version=C["version"], timeframe="1m",
        featureColumns=FIELDS, shape=[L,6], time_order="oldest_first", step_ms=STEP,
        features=NAMES, subwindow=61, lags=[0,1,2,3], dtype="float32", builder_sha256=builder_hash(),
        normalization="Within the current 64 closed bars. No fitted global transform."))
    write_json(MAN/"label-definition.json", dict(version=C["version"],
        mapping=dict(zip(("-1","0","1"),LABELS)), horizon=H, lookback=L,
        vol_period=C["volatility_period"], sigma_factor=C["sigma_factor"],
        min_log_return=C["min_log_return"], persistence=C["persistence"],
        fraction_of_band=C["fraction_of_band"],
        formula="b=max(min_log_return,sigma_factor*sqrt(H)*std(last 30 log returns,ddof=0)). "
                "For s in {-1,+1}, d[k]=s*log(close[t+k]/close[t]). "
                "Return s if d[H]>=b and count(d[k]>fraction_of_band*b)>=persistence, else 0.",
        unavailable="Exclude if any missing timestamp in [t-63,t+10] or outside the split.",
        label_available_timestamp="timestamp[t+10]+60000 ms (open-time convention)",
        code_sha256=code_hash("src/labels/__init__.py","src/features/__init__.py","configs/experiment.json")))


if __name__ == "__main__":
    schemas()
    make_split("train")
    make_split("validation")
