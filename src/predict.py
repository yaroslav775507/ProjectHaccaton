"""Frozen decision rule for offline evaluation and online use."""
import numpy as np
from src.features import NAMES


def probabilities(model, x):
    return np.concatenate([model.predict_proba(x[i:i+65536]) for i in range(0,len(x),65536)])


def classify(p, prior, exponent, margin):
    weights = p / np.asarray(prior)**exponent
    weights /= weights.sum(axis=1, keepdims=True)
    y = weights.argmax(axis=1).astype("int8") - 1
    gap = np.abs(weights[:, 2]-weights[:, 0])
    # Suppress ambiguous direction when the winning score barely beats the runner-up.
    win = np.maximum(weights[:, 2],weights[:, 0])
    y[(gap < margin) | (win-weights[:,1] < margin)] = 0
    return y


def rule(x, sign, threshold):
    z = x[:, NAMES.index("return_z_10")]
    return np.where(np.abs(z) >= threshold, sign*np.sign(z), 0).astype("int8")


def blend(history, weights):
    return sum(a*w for a,w in zip(history,weights,strict=True))


def predict_windows(bundle, windows):
    from src.features import build
    model, weights = bundle["model"], bundle["weights"]
    x = np.concatenate([build(windows, lag) for lag in range(len(weights))])
    p = blend(np.split(probabilities(model, x),len(weights)), weights)
    return classify(p, bundle["prior"], **bundle["policy"]), p
