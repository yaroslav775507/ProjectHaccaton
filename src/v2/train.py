"""Train the 45-feature direct control and two-stage direction model."""
import numpy as np
from threadpoolctl import threadpool_limits

from src.common import C, ROOT, write_json
from src.model import load_model
from src.predict import probabilities
from src.v2.classifier import TwoStage, estimator
from src.v2.data import split
from src.v2.release import CFG, META, OUT, save, schema
from src.v2.scoring import select, evaluate_model


def main():
    if C["version"] != CFG["reference"]:
        raise ValueError("unexpected reference version")
    ref, meta = load_model(ROOT)
    write_json(META / "feature-schema.json", schema())
    train, x, _ = split("train")
    y = train["y"]
    counts = np.bincount(y + 1, minlength=3)
    if not np.allclose(counts / counts.sum(), ref["prior"]):
        raise ValueError("changed reference population")
    print("Train", x.shape, counts, flush=True)
    models = {"v2": TwoStage().fit(x, y), "flat": estimator().fit(x, y)}
    print("Models fitted", models["v2"].train_counts_, flush=True)
    del train, y, x
    val, x, pos = split("validation")
    print("Validation", len(val), "with warmup views", len(x), flush=True)
    results = dict(reference=meta["model_version"], split="validation", n=len(val),
                   train_counts=counts.tolist(), selection=CFG["selection"], models={})
    for variant, model in models.items():
        raw = probabilities(model, x)
        search = select(val, raw, pos, ref["majority"])
        params = search["selected"]
        _, scores = evaluate_model(val, raw, pos, params, ref["prior"])
        artifact = save(variant, model, params, counts.tolist())
        results["models"][variant] = dict(model_version=artifact["model_version"],
                                         scores=scores, **search)
        print(variant, params, scores["temporal"], flush=True)
        del raw
    write_json(OUT / "validation.json", results)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
