import os
import sys
from pathlib import Path
import joblib
import sklearn
from src.common import C, ROOT, CONFIG, MAN, FIELDS, LABELS, L, read_json, builder_hash, sha
from src.features import NAMES


def load_model(release=None):
    """Only trusted, local releases. Hashes detect corruption, not malicious pickle files."""
    root = Path(release or os.getenv("MS_RELEASE", ROOT))
    folder = root / "manifests"
    meta = read_json(folder/"model-manifest.json")
    path = root/"artifacts"/meta["artifact"]
    schema = read_json(folder/"feature-schema.json")
    if (path.parent != root/"artifacts" or meta["version"] != C["version"] or
        meta["timeframe"] != "1m" or meta["sklearn"] != sklearn.__version__ or
        meta["python"] != ".".join(map(str,sys.version_info[:2])) or
        meta["config_sha256"] != sha(CONFIG) or meta["builder_sha256"] != builder_hash() or
        meta["predict_sha256"] != sha(ROOT/"src/predict.py") or
        meta["mapping"] != dict(zip(("-1","0","1"), LABELS)) or
        meta["sha256"] != sha(path) or meta["model_version"] != C["version"]+"-"+meta["sha256"][:12]):
        raise ValueError("model version or digest mismatch")
    for f in ("feature-schema.json","label-definition.json"):
        if sha(folder/f) != meta["hashes"][f]:
            raise ValueError("schema digest mismatch")
    if (schema["featureColumns"] != FIELDS or schema["features"] != NAMES or
        schema["shape"] != [L,6] or schema["builder_sha256"] != builder_hash()):
        raise ValueError("feature schema mismatch")
    bundle = joblib.load(path)
    if (bundle["features"] != NAMES or list(bundle["model"].classes_) != [-1,0,1] or
        bundle["model"].n_features_in_ != len(NAMES) or
        any(bundle[k] != meta[k] for k in ("version","weights","policy","prior","rule","majority"))):
        raise ValueError("artifact incompatible")
    return bundle, meta
