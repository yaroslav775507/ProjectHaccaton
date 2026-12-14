"""Two fitted binary models. Public probability order is SELL, NEUTRAL, BUY."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.common import C
from src.predict import blend, probabilities
from src.v2 import CFG
from src.v2.features import build


def estimator(**overrides):
    params = {**C["hist"], **overrides}
    return HistGradientBoostingClassifier(random_state=C["seed"], **params)


class TwoStage:
    """P(move | x) on every row and P(up | move, x) on true directional rows."""

    def fit(self, x, y):
        y = np.asarray(y)
        if not np.array_equal(np.unique(y), [-1, 0, 1]):
            raise ValueError("training requires all three direction labels")
        active = y != 0
        self.movement = estimator(**CFG["stages"]["movement"]).fit(x, active.astype("int8"))
        self.direction = estimator(**CFG["stages"]["direction"]).fit(
            x[active], (y[active] == 1).astype("int8")
        )
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.array([-1, 0, 1])
        self.train_counts_ = {"movement": len(y), "direction": int(active.sum())}
        return self

    def predict_proba(self, x):
        move = self.movement.predict_proba(x)[:, 1]
        up = self.direction.predict_proba(x)[:, 1]
        return np.column_stack([move * (1 - up), 1 - move, move * up])


def components(p):
    """Return P(move) and P(up | move) after causal probability smoothing."""
    move = p[:, 0] + p[:, 2]
    up = np.divide(p[:, 2], move, out=np.full_like(move, 0.5), where=move > 0)
    return move, up


def decide(move, up, move_min, side_min):
    """A direction is released only if both the movement and sign gates pass."""
    confident = (move >= move_min) & (np.maximum(up, 1 - up) >= side_min)
    return np.where(confident, np.sign(up - 0.5), 0).astype("int8")


def smooth(raw, positions, weights):
    if len(positions) == 0 or positions.min() < len(weights) - 1:
        raise ValueError("history missing at segment start")
    return blend([raw[positions - lag] for lag in range(len(weights))], weights)


def predict_windows(bundle, windows):
    weights = bundle["weights"]
    x = np.concatenate([build(windows, lag) for lag in range(len(weights))])
    p = blend(np.split(probabilities(bundle["model"], x), len(weights)), weights)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("invalid class probabilities")
    return decide(*components(p), **bundle["policy"]), p
