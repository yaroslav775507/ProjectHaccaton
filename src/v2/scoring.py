"""Shared validation and test metrics, including conditional stage diagnostics."""
import numpy as np

from src.metrics import adjacent, summarize, temporal
from src.predict import classify
from src.v2.classifier import components, decide, smooth
from src.v2 import CFG


def report(d, pred):
    return {**summarize(d["y"], pred), "temporal": temporal(d, pred)}


def stage_scores(y, move, up, policy):
    truth = y != 0
    gate = move >= policy["move_min"]
    tp = int((truth & gate).sum())
    n = int(truth.sum())
    confident = np.maximum(up, 1 - up) >= policy["side_min"]
    sign_correct = np.sign(up - .5) == y
    selected = truth & gate & confident
    return dict(
        movement=dict(precision=tp / max(int(gate.sum()), 1), recall=tp / max(n, 1),
                      f1=2 * tp / max(int(gate.sum()) + n, 1),
                      support=n, passed=int(gate.sum()), brier=float(np.mean((move-truth)**2))),
        direction=dict(true_movement_rows=n,
                       accuracy_on_true_moves=float(sign_correct[truth].mean()),
                       accuracy_on_accepted_true_moves=int((selected & sign_correct).sum()) /
                       max(int(selected.sum()), 1), accepted_true_moves=int(selected.sum()),
                       rejected_after_gate=int((gate & ~confident).sum())))


def evaluate_model(d, raw, pos, params, prior):
    p = smooth(raw, pos, params["weights"])
    move, up = components(p)
    pred = decide(move, up, **params["policy"])
    result = report(d, pred)
    result["stages"] = stage_scores(d["y"], move, up, params["policy"])
    result["mean_confidence"] = float(p[np.arange(len(pred)), pred+1].mean())
    # Hold the decision rule fixed to isolate the effect of representation and architecture.
    ref = CFG["comparison"]
    base = smooth(raw, pos, ref["weights"])
    same = classify(base, prior, ref["exponent"], ref["margin"])
    result["common_policy"] = report(d, same)
    return pred, result


def select(d, raw, pos, majority):
    """Fitting the gate thresholds is allowed only on validation."""
    target = d["y"]
    floor = float(np.mean(target == majority))
    connected = adjacent(d)
    grid = []
    for weights in CFG["smoothers"]:
        move, up = components(smooth(raw, pos, weights))
        for m in CFG["move_min"]:
            for s in CFG["side_min"]:
                pred = decide(move, up, m, s)
                stats = summarize(target, pred)
                grid.append(dict(weights=weights, policy=dict(move_min=m, side_min=s),
                                 accuracy=stats["accuracy"], macro_f1=stats["macro_f1"],
                                 switches=int(np.count_nonzero(connected & (np.diff(pred) != 0)))))
    feasible = [row for row in grid if row["accuracy"] >= floor]
    pool = feasible or grid
    best = max(row["macro_f1"] for row in pool)
    shortlist = [row for row in pool if row["macro_f1"] >= best - CFG["f1_tolerance"]]
    choice = min(shortlist, key=lambda row: (row["switches"], -row["macro_f1"], -row["accuracy"]))
    return dict(selected=choice, accuracy_floor=floor, feasible_count=len(feasible),
                highest_feasible_macro_f1=best if feasible else None, candidates=grid)
