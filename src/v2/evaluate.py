"""Frozen comparison on the six already-used v1 test dates. No fitting here."""
import numpy as np
from threadpoolctl import threadpool_limits

from src.common import MAN, REPORT, ROOT, read_json, write_json, utc, sha
from src.features import NAMES as BASE_NAMES
from src.metrics import summarize
from src.model import load_model
from src.predict import classify, probabilities, rule
from src.v2.classifier import smooth
from src.v2.data import split
from src.v2.release import CFG, OUT, load
from src.v2.scoring import evaluate_model, report


def main():
    ref, meta = load_model(ROOT)
    validation = read_json(OUT / "validation.json")
    if meta["model_version"] != validation["reference"]:
        raise ValueError("reference mismatch")
    models = {}
    versions = {"v1": meta["model_version"]}
    for variant in ("flat", "v2"):
        model, info = load(variant, ROOT, verify_training=True)
        record = validation["models"][variant]
        if (info["model_version"] != record["model_version"] or
                any(model[k] != record["selected"][k] for k in ("policy", "weights"))):
            raise ValueError("selected model or thresholds changed")
        versions[variant] = info["model_version"]
        models[variant] = model
    d, x, pos = split("test")
    y = d["y"]
    raw = probabilities(ref["model"], x[:, :len(BASE_NAMES)])
    pred = dict(majority=np.full_like(y, ref["majority"]),
                rule=rule(d["x"], **ref["rule"]),
                v1=classify(smooth(raw, pos, ref["weights"]), ref["prior"], **ref["policy"]))
    results = {name: report(d, v) for name, v in pred.items()}
    old_report = read_json(REPORT / "test.json")
    if old_report["results"]["model"] != results["v1"]:
        raise ValueError("comparison does not reproduce original v1 results")
    params = CFG["comparison"]
    fixed = classify(smooth(raw, pos, params["weights"]), ref["prior"],
                     params["exponent"], params["margin"])
    results["v1"]["common_policy"] = report(d, fixed)
    del raw, fixed
    for name, bundle in models.items():
        raw = probabilities(bundle["model"], x)
        pred[name], results[name] = evaluate_model(d, raw, pos, bundle, ref["prior"])
        del raw
        print(name, versions[name], "macro_f1", results[name]["macro_f1"],
              "accuracy", results[name]["accuracy"], results[name]["temporal"], flush=True)
    dates = d["t"].astype("datetime64[ms]").astype("datetime64[D]")
    daily = {}
    for date in np.unique(dates):
        mask = dates == date
        daily[str(date)] = {k: summarize(y[mask], v[mask]) for k, v in pred.items()}
    scores = dict(versions=versions, evaluation="retrospective_v1_test",
                  test_manifest_sha256=sha(MAN / "test.json"), n=len(d),
                  first=utc(d["t"].min()), last=utc(d["t"].max()), days=daily,
                  results=results, common_policy=CFG["comparison"])
    write_json(OUT / "comparison.json", scores)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
