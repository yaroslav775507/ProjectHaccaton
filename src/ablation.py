"""Validation-only control model, remove all five RD features."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from src.common import C, REPORT, write_json, read_json
from src.data.prepare import load
from src.features import NAMES
from src.metrics import summarize
from src.predict import blend, classify
from src.history import lagged


def main():
    v = read_json(REPORT/"validation.json")
    train, val = load("train"), load("validation")
    if any(n.startswith("rd") for n in NAMES[5:]):
        raise ValueError("check RD feature positions")
    m = HistGradientBoostingClassifier(random_state=C["seed"], **C["hist"])
    m.fit(train["x"][:,5:],train["y"])
    weights = v["weights"]
    p = blend(lagged(val,m,len(weights),slice(5,None)), weights)
    fixed = summarize(val["y"],classify(p,v["prior"],**v["policy"]))
    tuned = max((dict(exponent=e, margin=g, macro_f1=summarize(val["y"],classify(
        p,v["prior"],e,g))["macro_f1"]) for e in C["prior_exponents"] for g in C["margins"]),
        key=lambda r:r["macro_f1"])
    write_json(REPORT/"without-rd.json",dict(weights=weights, fixed=fixed, tuned=tuned))
    print("validation without RD",fixed["macro_f1"],tuned)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
