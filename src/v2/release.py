"""Versioned v2 release. Refuse mixed schemas, changed code or untrusted versions."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

from src.common import (C, FIELDS, LABELS, L, ROOT, REPORT, MAN,
                        code_hash, read_json, sha, write_json)
from src.v2 import CFG
from src.v2.classifier import TwoStage
from src.v2.features import NAMES, AVERAGES, HORIZONS

OUT = REPORT / "v2"
META = MAN / "v2"
VERSIONS = {"v2": CFG["version"], "flat": CFG["version"] + "-flat"}
MAPPING = dict(zip(("-1", "0", "1"), LABELS))
FILES = ("src/v2/__init__.py", "src/v2/features.py", "src/v2/classifier.py", "src/features/__init__.py",
         "src/predict.py", "src/common.py", "configs/experiment.json", "configs/experiment-v2.json")
TRAIN_FILES = ("src/v2/train.py", "src/v2/data.py", "src/v2/scoring.py",
               "src/metrics.py", "src/data/prepare.py", "src/labels/__init__.py")


def schema():
    return dict(version=CFG["version"], timeframe="1m", shape=[L, len(FIELDS)],
                featureColumns=FIELDS, features=NAMES, dtype="float32", subwindow=61,
                lags=[0, 1, 2, 3], time_order="oldest_first", step_ms=60000,
                horizons=list(HORIZONS), mean_windows=list(AVERAGES),
                rd_scale=100, rd_epsilon=1e-6, price_sigma_floor=1e-5,
                builder_sha256=code_hash(*FILES))


def manifest_name(variant):
    return {"v2": "model-manifest.json", "flat": "flat-manifest.json"}[variant]


def save(variant, model, selected, counts):
    path = ROOT / "artifacts" / (VERSIONS[variant] + ".joblib")
    path.parent.mkdir(exist_ok=True)
    spec = dict(variant=variant, version=VERSIONS[variant], features=NAMES,
                weights=selected["weights"], policy=selected["policy"])
    tmp = path.with_suffix(".tmp")
    joblib.dump(dict(model=model, **spec), tmp, compress=3)
    tmp.replace(path)
    digest = sha(path)
    meta = dict(**spec, artifact=path.name, sha256=digest, model_version=spec["version"]+"-"+digest[:12],
                architecture="movement_then_direction" if variant=="v2" else "multiclass",
                classes=MAPPING, timeframe="1m", input_shape=[64, 6], train_counts=counts,
                stages=model.train_counts_ if variant=="v2" else {"multiclass": sum(counts)},
                estimator_params=({k: {**C["hist"], **v} for k, v in CFG["stages"].items()}
                                  if variant=="v2" else {"multiclass": C["hist"]}),
                python=".".join(map(str, sys.version_info[:2])), sklearn=sklearn.__version__,
                inference_sha256=code_hash(*FILES), training_sha256=code_hash(*TRAIN_FILES),
                hashes={f: sha(MAN / f) for f in ("dataset-manifest.json", "train.json",
                        "validation.json", "label-definition.json", "v2/feature-schema.json")})
    write_json(META / manifest_name(variant), meta)
    return meta


def load(variant="v2", release=None, verify_training=False):
    """Only load a trusted local joblib file. Checksums guard against mixed releases."""
    root = Path(release or os.getenv("MS_RELEASE", ROOT))
    folder = root / "manifests"
    meta = read_json(folder / "v2" / manifest_name(variant))
    version = VERSIONS[variant]
    path = root / "artifacts" / (version + ".joblib")
    if (meta["version"] != version or meta["variant"] != variant or
            meta["artifact"] != path.name or sha(path) != meta["sha256"] or
            meta["model_version"] != version + "-" + meta["sha256"][:12] or
            meta["sklearn"] != sklearn.__version__ or meta["timeframe"] != "1m" or
            meta["python"] != ".".join(map(str, sys.version_info[:2])) or
            meta["classes"] != MAPPING or meta["features"] != NAMES or
            meta["input_shape"] != [64, 6] or meta["inference_sha256"] != code_hash(*FILES) or
            read_json(folder / "v2/feature-schema.json") != schema()):
        raise ValueError("incompatible model, code or feature schema")
    required = ["label-definition.json", "v2/feature-schema.json"]
    if verify_training:
        required += ["dataset-manifest.json", "train.json", "validation.json"]
        if meta["training_sha256"] != code_hash(*TRAIN_FILES):
            raise ValueError("training code changed")
    if any(sha(folder/f) != meta["hashes"][f] for f in required):
        raise ValueError("release manifest mismatch")
    bundle = joblib.load(path)
    model = bundle["model"]
    if (any(bundle[k] != meta[k] for k in ("variant","version","features","weights","policy"))
            or list(model.classes_) != [-1,0,1] or model.n_features_in_ != len(NAMES)
            or isinstance(model, TwoStage) != (variant == "v2")
            or bundle["weights"] not in CFG["smoothers"] or not np.isclose(sum(bundle["weights"]), 1)
            or set(bundle["policy"]) != {"move_min","side_min"}
            or any(t not in CFG[k] for k,t in bundle["policy"].items())):
        raise ValueError("incompatible classifier")
    if variant == "v2":
        for stage in (model.movement, model.direction):
            if list(stage.classes_) != [0,1] or stage.n_features_in_ != len(NAMES):
                raise ValueError("incompatible binary stage")
    return bundle, meta
