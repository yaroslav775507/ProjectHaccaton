from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
MAN = ROOT / "manifests"
REPORT = ROOT / "reports"
CONFIG = ROOT / "configs/experiment.json"
C = json.loads(CONFIG.read_text())
STEP = 60_000
L, H = C["lookback"], C["horizon"]
FIELDS = ["rd_value", "open", "high", "low", "close", "volume"]
LABELS = ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]
SOURCE = Path(os.getenv("MS_DATA_DIR", ROOT.parent / C["source"])).expanduser()
MODEL = ROOT / "artifacts" / (C["version"] + ".joblib")


def ms(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()*1000)


def utc(ts):
    return datetime.fromtimestamp(int(ts)/1000, tz=timezone.utc).isoformat()


def bounds(split):
    return tuple(map(ms, C["intervals_utc_exclusive_end"][split]))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def code_hash(*files):
    return hashlib.sha256("".join(sha(ROOT / f) for f in files).encode()).hexdigest()


def builder_hash():
    return code_hash("src/features/__init__.py", "src/common.py", "configs/experiment.json")
