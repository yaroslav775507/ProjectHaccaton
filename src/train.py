"""Train only on train, choose operating point only on validation."""
from itertools import product
import sys
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from src.common import (C, MODEL, MAN, LABELS, REPORT, CONFIG, write_json, sha, builder_hash,
                        code_hash, read_json)
from src.data.prepare import load
from src.features import NAMES
from src.metrics import adjacent, summarize, temporal
from src.predict import blend, classify, rule
from src.history import lagged


def main():
    train = load("train")
    val = load("validation")
    y = val["y"]
    counts = np.bincount(train["y"]+1, minlength=3)
    if counts.min() == 0:
        raise ValueError("all labels must be represented")
    prior = counts / counts.sum()
    majority = int(counts.argmax()-1)
    model = HistGradientBoostingClassifier(random_state=C["seed"], **C["hist"])
    model.fit(train["x"],train["y"])
    print("train",counts,"iterations",model.n_iter_,flush=True)
    history = lagged(val, model, max(map(len,C["smoothers"])))
    connected = adjacent(val)
    def score(pred, **params):
        return dict(**params, macro_f1=summarize(y,pred)["macro_f1"],
                    switches=int((connected & (np.diff(pred)!=0)).sum()))
    rules = [score(rule(val["x"],s,t),sign=s,threshold=t)
             for s,t in product([1,-1],C["rule_z"])]
    best_rule = max(rules,key=lambda r:r["macro_f1"])
    rule_params = {k:best_rule[k] for k in ("sign","threshold")}
    candidates = []
    for weights in C["smoothers"]:
        p = blend(history[:len(weights)],weights)
        candidates.extend(score(classify(p,prior,e,m),exponent=e,margin=m,weights=weights)
                          for e,m in product(C["prior_exponents"],C["margins"]))
        print(weights, max(x["macro_f1"] for x in candidates if x["weights"]==weights),flush=True)
    best_f1 = max(r["macro_f1"] for r in candidates)
    best = min((r for r in candidates if r["macro_f1"]>=best_f1-C["f1_tolerance"]),
               key=lambda r:(r["switches"],-r["macro_f1"]))
    policy = {k:best[k] for k in ("exponent","margin")}
    weights = best["weights"]
    p = blend(history[:len(weights)],weights)
    predictions = dict(majority=np.full_like(y,majority), rule=rule(val["x"],**rule_params),
                       raw_model=(history[0].argmax(axis=1)-1).astype("int8"),
                       unsmoothed=classify(history[0],prior,**policy), model=classify(p,prior,**policy))
    val_results = {name:dict(**summarize(y,pred),temporal=temporal(val,pred))
                   for name,pred in predictions.items()}
    params = dict(weights=weights, policy=policy, prior=prior.tolist(), majority=majority, rule=rule_params)
    print("parameters",params,flush=True)
    print("validation", {k:round(v["macro_f1"],6) for k,v in val_results.items()},flush=True)
    write_json(REPORT/"validation.json",dict(train_counts=counts.tolist(), **params,
               rules=rules, candidates=candidates, results=val_results))
    MODEL.parent.mkdir(exist_ok=True)
    tmp = MODEL.with_suffix(".tmp")
    joblib.dump(dict(model=model, **params, version=C["version"],features=NAMES),tmp,compress=3)
    tmp.replace(MODEL)
    digest = sha(MODEL)
    manifest = dict(version=C["version"], model_version=C["version"]+"-"+digest[:12],
                    sha256=digest, artifact=MODEL.name, sklearn=sklearn.__version__,
                    python=".".join(map(str,sys.version_info[:2])), timeframe="1m",
                    mapping=dict(zip(("-1","0","1"),LABELS)), **params,
                    hashes={k:sha(MAN/k) for k in ("dataset-manifest.json","feature-schema.json",
                             "label-definition.json","train.json","validation.json")},
                    config_sha256=sha(CONFIG), builder_sha256=builder_hash(),
                    train_sha256=code_hash("src/train.py","src/metrics.py","src/history.py"),
                    predict_sha256=sha(CONFIG.parents[1]/"src/predict.py"))
    write_json(MAN/"model-manifest.json",manifest)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
