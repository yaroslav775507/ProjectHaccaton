"""Run a clean rebuild under Project/.cache, compare with the stored test report."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from src.common import ROOT, CACHE, SOURCE, REPORT, read_json


def main():
    parser = argparse.ArgumentParser(description="Rebuild from raw CSV in a temporary local directory")
    parser.add_argument("--v2", action="store_true", help="also fit and compare 45-feature models")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    env = dict(os.environ, MS_DATA_DIR=str(SOURCE.resolve()), OMP_NUM_THREADS="4")
    with tempfile.TemporaryDirectory(prefix="replay-",dir=CACHE) as temp:
        target = Path(temp)
        for folder in ("src","configs"):
            shutil.copytree(ROOT/folder,target/folder,ignore=shutil.ignore_patterns("__pycache__"))
        modules = ["src.data.audit","src.data.prepare","src.train","src.ablation","src.evaluate"]
        if args.v2:
            modules += ["src.v2.train", "src.v2.evaluate"]
        for module in modules:
            print("Rebuilding",module,flush=True)
            subprocess.run([sys.executable,"-m",module],cwd=target,check=True,env=env)
        fresh=read_json(target/"reports/test.json")
        current=read_json(REPORT/"test.json")
        if fresh["results"]!=current["results"] or fresh["days"]!=current["days"]:
            raise RuntimeError("metrics differ from reference")
        print("Reproduction passed. All reported test scores and daily tables match.")
        print("Identical model SHA-256:",fresh["model_sha256"]==current["model_sha256"])
        if args.v2:
            new = read_json(target / "reports/v2/comparison.json")
            old = read_json(REPORT / "v2/comparison.json")
            if new["results"] != old["results"] or new["days"] != old["days"]:
                raise RuntimeError("v2 daily metrics or aggregate scores differ")
            print("Matching v2 test metrics, temporal metrics and daily results.")
            for file in ("model-manifest.json", "flat-manifest.json"):
                a = read_json(target / "manifests/v2" / file)
                b = read_json(ROOT / "manifests/v2" / file)
                if (a["weights"], a["policy"]) != (b["weights"], b["policy"]):
                    raise RuntimeError("different selected settings")
                print(a["variant"], "identical SHA-256", a["sha256"] == b["sha256"])


if __name__=="__main__":
    main()
