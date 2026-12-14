"""One causal function for historical batches and a single READY window."""
import numpy as np
from src.common import C, L, FIELDS

NAMES = [
    "rd", "rd_delta_1", "rd_delta_10", "rd_delta_60", "rd_z_30",
    "sigma_30", "sigma_5_ratio", "return_z_1", "return_z_3", "return_z_5",
    "return_z_10", "return_z_20", "return_z_60", "up_share_10",
    "up_share_30", "flat_share_30", "range_pos_10", "range_pos_61",
    "last_range", "body", "close_pos", "range_mean_10",
    "log_volume_z", "log_volume_shift", "distance_sma_10", "distance_sma_30",
    "return_autocorr_30"
]


def sigma(past_returns):
    return past_returns[:, -C["volatility_period"]:].std(axis=1, ddof=0)


def build(windows, lag=0):
    a = np.asarray(windows, dtype=np.float64)
    if a.ndim != 3 or a.shape[1:] != (L, len(FIELDS)):
        raise ValueError("expected [batch,64,6]")
    if lag not in (0, 1, 2, 3):
        raise ValueError("invalid lag")
    # Four trailing 61-point views fit in exactly one 64-bar API request.
    a = a[:, 3-lag:L-lag]
    rd, op, hi, lo, cl, vol = (np.ascontiguousarray(a[:, :, j]) for j in range(6))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        logp = np.log(cl)
        r = np.diff(logp, axis=1)
        s = sigma(r)
        scale = np.maximum(s, 1e-5)
        v = np.log1p(vol)
        span = np.log(hi) - np.log(lo)
        def pos(n):
            low = lo[:, -n:].min(axis=1)
            high = hi[:, -n:].max(axis=1)
            return (cl[:, -1] - low) / np.maximum(high - low, 1e-15) - 0.5
        def z(x):
            x = x[:, -30:]
            return (x[:, -1]-x.mean(axis=1))/(x.std(axis=1)+1e-8)
        out = np.column_stack([
            rd[:, -1], *(rd[:, -1]-rd[:, -1-k] for k in (1,10,60)), z(rd),
            s, r[:, -5:].std(axis=1)/scale,
            *((logp[:, -1]-logp[:, -1-k])/(scale*np.sqrt(k)) for k in (1,3,5,10,20,60)),
            (r[:, -10:]>0).mean(axis=1), (r[:, -30:]>0).mean(axis=1),
            (r[:, -30:]==0).mean(axis=1), pos(10), pos(61), span[:, -1]/scale,
            (logp[:, -1]-np.log(op[:, -1]))/scale, pos(1),
            span[:, -10:].mean(axis=1)/scale, z(v),
            v[:, -5:].mean(axis=1)-v[:, -30:].mean(axis=1),
            *((logp[:, -1]-logp[:, -k:].mean(axis=1))/(scale*np.sqrt(k)) for k in (10,30)),
            (r[:, -30:-1]*r[:, -29:]).mean(axis=1)/scale**2
        ]).astype("float32")
    if not np.isfinite(out).all() or out.shape[1] != len(NAMES):
        raise ValueError("invalid derived features")
    return out
