"""Historical target. Future closes are deliberately isolated here."""
import numpy as np
from src.common import C, H, L
from src.features import sigma


def direction(history_close, future_close):
    if (history_close.shape[1:] != (L,) or future_close.shape != (len(history_close), H)):
        raise ValueError("incomplete label horizon")
    logp = np.log(history_close)
    vol = sigma(np.diff(logp, axis=1))
    band = np.maximum(C["min_log_return"], C["sigma_factor"] * np.sqrt(H) * vol)
    delta = np.log(future_close) - logp[:, -1:]
    partial = C["fraction_of_band"]*band[:, None]
    buy = (delta[:, -1] >= band) & ((delta > partial).sum(axis=1) >= C["persistence"])
    sell = (delta[:, -1] <= -band) & ((delta < -partial).sum(axis=1) >= C["persistence"])
    return buy.astype("int8") - sell.astype("int8")
