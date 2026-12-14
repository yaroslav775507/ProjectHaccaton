"""The original 27 features plus 18 causal RD/price measures."""
import numpy as np

from src.common import L
from src.features import NAMES as BASE_NAMES, build as base_build

HORIZONS = (3, 10, 30, 60)
AVERAGES = (5, 15, 30, 60)
NAMES = [
    *BASE_NAMES, "rd_sigma_30", "rd_price_sigma_ratio_30",
    *(f"{name}_{h}" for h in HORIZONS
      for name in ("rd_change_z", "rd_price_z_gap", "rd_price_return_gap")),
    *(f"rd_price_mean_gap_{h}" for h in AVERAGES),
]
SIGMA_INDEX = BASE_NAMES.index("sigma_30")


def build(windows, lag=0):
    """For lag k all features end at the same bar t-k. Shape [N,64,6] -> [N,45]."""
    a = np.asarray(windows, dtype=np.float64)
    base = base_build(a, lag)
    view = a[:, 3 - lag:L - lag]
    rd = np.ascontiguousarray(view[:, :, 0])
    logp = np.log(np.ascontiguousarray(view[:, :, 4]))
    sigma = np.maximum(base[:, SIGMA_INDEX], 1e-5).astype("float64")
    rd_sigma = np.diff(rd[:, -31:], axis=1).std(axis=1)
    # 100 is a fixed experiment scale. The supplier has not specified RD units.
    extra = [rd_sigma, rd_sigma / (100 * sigma)]
    for h in HORIZONS:
        dr = rd[:, -1] - rd[:, -1 - h]
        dp = logp[:, -1] - logp[:, -1 - h]
        rz = dr / (np.sqrt(h) * (rd_sigma + 1e-6))
        pz = dp / (np.sqrt(h) * sigma)
        extra.extend((rz, rz - pz, (dr / 100 - dp) / (np.sqrt(h) * sigma)))
    for h in AVERAGES:
        dr = rd[:, -1] - rd[:, -h:].mean(axis=1)
        dp = logp[:, -1] - logp[:, -h:].mean(axis=1)
        extra.append((dr / 100 - dp) / (np.sqrt(h) * sigma))
    result = np.column_stack([base, *extra]).astype("float32")
    if result.shape[1] != len(NAMES) or not np.isfinite(result).all():
        raise ValueError("invalid v2 features")
    return result
