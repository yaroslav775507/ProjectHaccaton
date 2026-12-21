"""Replay adapters. The two fixed baselines need only the published V1 policy."""
import os
from pathlib import Path

import numpy as np

from src.common import MAN, ROOT, read_json
from src.features import build
from src.infer import predict_windows
from src.model import load_model
from src.predict import rule
from src.v2 import release

MODELS = {
    "v2": ("V2", "Две ступени: наличие движения и его направление"),
    "flat": ("Flat", "Один классификатор, 45 признаков"),
    "v1": ("V1", "Исходная модель, 27 признаков"),
    "rule": ("Rule", "Правило по доходности за 10 минут с учётом волатильности"),
    "majority": ("Majority", "Самый частый класс обучающей выборки"),
}


def available(key):
    if key in ("rule", "majority"):
        return True
    root = Path(os.getenv("MS_RELEASE", ROOT))
    name = "model-manifest.json" if key == "v1" else "v2/" + release.manifest_name(key)
    manifest = root / "manifests" / name
    return manifest.is_file() and (root / "artifacts" / read_json(manifest)["artifact"]).is_file()


def load_variant(key):
    if key in ("rule", "majority"):
        meta = read_json(MAN / "model-manifest.json")
        return {key: meta[key]}, {"model_version": key + "-" + meta["version"]}
    return load_model() if key == "v1" else release.load(key)


def predict(key, bundle, windows):
    if key == "majority":
        return np.full(len(windows), bundle[key], dtype=int), None
    if key == "rule":
        return rule(build(windows), **bundle[key]), None
    return predict_windows(bundle, windows)
